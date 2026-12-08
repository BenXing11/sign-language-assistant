"""The only two places this app talks to Groq.

Both calls happen on the server so the API key never reaches the browser, and
both are given explicit timeouts: a hackathon demo that hangs is worse than one
that says "the model did not answer".
"""

from __future__ import annotations

import json
from typing import Any

import httpx

from app import config

BASE = "https://api.groq.com/openai/v1"
TIMEOUT = httpx.Timeout(20.0, connect=8.0)


class GroqError(RuntimeError):
    """Something the UI should show as a plain sentence."""


def _headers() -> dict[str, str]:
    if not config.GROQ_API_KEY:
        raise GroqError(
            "No Groq key is configured on the server. Add GROQ_API_KEY to .env "
            "(or to the Render environment) and restart."
        )
    return {
        "Authorization": f"Bearer {config.GROQ_API_KEY}",
        "Content-Type": "application/json",
    }


CLEANUP_SYSTEM = """You tidy up text that a Deaf signer fingerspelled to a camera.

The input is the raw letter stream the classifier produced. Letters are usually
right; word boundaries are missing; occasionally one letter is wrong.

Rules:
1. Insert spaces and punctuation so the result reads as English.
2. Fix a letter only when the surrounding letters make the intended word
   obvious. Otherwise leave it exactly as it is.
3. Never add words that were not spelled, never answer the signer, never
   explain, never translate to another language.
4. If the input is already clean, return it unchanged.
5. Write the result in normal sentence case, not all capitals. Keep names
   capitalised.

Reply with JSON only, in this shape:
{"text": "<the tidied text>", "confidence": "high"|"medium"|"low", "note": "<one short sentence for the signer, or an empty string>"}

Polish the wording only; keep the meaning the signer's own."""


async def cleanup_letters(letters: str) -> dict[str, Any]:
    """Turn a fingerspelled letter stream into readable text."""
    payload = {
        "model": config.LLM_MODEL,
        "messages": [
            {"role": "system", "content": CLEANUP_SYSTEM},
            {"role": "user", "content": letters},
        ],
        "temperature": 0.2,
        "max_completion_tokens": 400,
        "response_format": {"type": "json_object"},
        "reasoning_effort": "low",
    }

    try:
        async with httpx.AsyncClient(timeout=TIMEOUT) as client:
            response = await client.post(f"{BASE}/chat/completions", headers=_headers(), json=payload)
    except httpx.HTTPError as error:
        raise GroqError(f"Could not reach Groq: {error}") from error

    if response.status_code != 200:
        raise GroqError(f"Groq returned {response.status_code}: {response.text[:200]}")

    body = response.json()
    content = (body.get("choices") or [{}])[0].get("message", {}).get("content") or ""

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        # A model that ignores the JSON request should not break the app; the
        # raw answer is still more useful than an error.
        return {"text": content.strip() or letters, "confidence": "low", "note": "", "raw": True}

    return {
        "text": str(parsed.get("text", letters)).strip(),
        "confidence": str(parsed.get("confidence", "low")),
        "note": str(parsed.get("note", "")).strip(),
        "model": body.get("model", config.LLM_MODEL),
    }


async def transcribe(audio: bytes, filename: str, content_type: str) -> str:
    """Speech to text with Whisper. Returns the plain transcript."""
    files = {"file": (filename, audio, content_type)}
    data = {
        "model": config.WHISPER_MODEL,
        "response_format": "json",
        "temperature": "0",
    }
    headers = {"Authorization": f"Bearer {config.GROQ_API_KEY}"}

    if not config.GROQ_API_KEY:
        raise GroqError(
            "No Groq key is configured on the server. Add GROQ_API_KEY to .env "
            "(or to the Render environment) and restart."
        )

    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(45.0, connect=8.0)) as client:
            response = await client.post(
                f"{BASE}/audio/transcriptions", headers=headers, data=data, files=files
            )
    except httpx.HTTPError as error:
        raise GroqError(f"Could not reach Groq: {error}") from error

    if response.status_code != 200:
        raise GroqError(f"Groq returned {response.status_code}: {response.text[:200]}")

    return str(response.json().get("text", "")).strip()
