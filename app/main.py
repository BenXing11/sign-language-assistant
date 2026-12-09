"""FastAPI app: serves the static frontend and a small JSON API.

Stage 1 had no model and no Groq calls - just the camera pages and the config
handshake so the browser and the backend agree on vocabulary. Stage 2 added the
fingerspelling classifier and the evaluation page that reports how well it
actually did. Stage 4 adds the two server-side Groq calls (cleanup and
transcription); the browser never sees the key.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from datetime import datetime, timezone
from urllib.parse import urlparse

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from app import __version__, config, cues, groq

app = FastAPI(title="Sign Language Assistant", version=__version__)

PAGES = {
    "/": "index.html",
    "/record": "record.html",
    "/calibrate": "calibrate.html",
    "/eval": "eval.html",
    "/talk": "talk.html",
}

# A fingerspelled sentence is short; anything larger is a mistake or abuse.
MAX_LETTERS = 2000
MAX_AUDIO_BYTES = 12 * 1024 * 1024
AUDIO_TYPES = (
    "audio/webm",
    "audio/ogg",
    "audio/wav",
    "audio/x-wav",
    "audio/mp4",
    "audio/mpeg",
)

# Local-only recording intake. Small enough to stay JSON, large enough for a
# three-hold take of every letter.
SESSION_PURPOSES = ("calibration", "check")
SESSION_MAX_BYTES = 5 * 1024 * 1024
SESSION_MAX_HOLDS = 400
SESSION_MAX_FRAMES = 120
SESSION_MAX_VALUE = 1e4
SESSION_LABELS = set(config.LETTERS) | set(config.WORD_SIGNS) | set(config.CONTROL_LABELS)


class CleanupRequest(BaseModel):
    letters: str = Field(..., min_length=0, max_length=MAX_LETTERS)


class CueRequest(BaseModel):
    text: str = Field(..., min_length=0, max_length=MAX_LETTERS)


class SessionRequest(BaseModel):
    purpose: str = Field(..., min_length=1, max_length=20)
    note: str = Field("", max_length=80)
    payload: dict = Field(...)


def _report(name: str) -> dict | None:
    """Read a report the training scripts wrote, or None if it does not exist.

    Returning None rather than inventing defaults is the point: the page has to
    be able to say "not measured yet" and mean it.
    """
    path = config.EVAL / name
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


def _sessions_allowed(request: Request) -> bool:
    """True only for the developer's own machine.

    The deployed app must not accept recordings: Render's disk is ephemeral, and
    a public write endpoint would be an upload primitive for strangers. Anything
    with a Render environment variable, a forwarded address, or a non-loopback
    origin is refused, and the route answers 404 so it looks like it does not
    exist. The browser then falls back to a download.
    """
    if os.getenv("RENDER"):
        return False
    if request.headers.get("x-forwarded-for"):
        return False
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        return False
    origin = request.headers.get("origin")
    if origin:
        try:
            if urlparse(origin).hostname not in ("127.0.0.1", "::1", "localhost"):
                return False
        except ValueError:
            return False
    return True


def _session_slug(note: str) -> str:
    """A filename fragment made only of characters this code chose.

    The note is user text, so it is lowercased and reduced to [a-z0-9-]; the
    directory and extension are fixed here, never taken from the request.
    """
    cleaned = re.sub(r"[^a-z0-9]+", "-", note.lower()).strip("-")
    return cleaned[:24] or "session"


@app.middleware("http")
async def _sessions_gateway(request: Request, call_next):
    """Refuse the session route before its body is parsed, not after.

    FastAPI parses a JSON body before the endpoint runs, so a guard inside the
    handler alone would let a remote caller make this process read a large body
    only to answer 404. Checking here keeps the deployed app from doing any of
    that work, and keeps a local caller inside the size this build accepts.
    """
    if request.url.path in ("/api/sessions", "/api/sessions/"):
        if not _sessions_allowed(request):
            return JSONResponse({"detail": "Not Found"}, status_code=404)
        length = request.headers.get("content-length")
        if length:
            try:
                too_big = int(length) > SESSION_MAX_BYTES + 64 * 1024
            except ValueError:
                too_big = True
            if too_big:
                return JSONResponse({"detail": "Too large"}, status_code=413)
    return await call_next(request)


def _validate_session(payload: dict) -> dict[str, int]:
    """Check the export before it touches the disk, and count holds per label."""
    if payload.get("schema") != "slr-samples/1":
        raise HTTPException(status_code=400, detail="Not a slr-samples/1 recording.")
    if payload.get("normalizer") != config.NORMALIZER:
        raise HTTPException(
            status_code=400,
            detail=f"Recording uses {payload.get('normalizer')!r}; this build is {config.NORMALIZER!r}.",
        )

    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise HTTPException(status_code=400, detail="The recording has no samples.")
    if len(samples) > SESSION_MAX_HOLDS:
        raise HTTPException(status_code=413, detail=f"More than {SESSION_MAX_HOLDS} holds.")

    counts: dict[str, int] = {}
    for sample in samples:
        if not isinstance(sample, dict):
            raise HTTPException(status_code=400, detail="A sample is not an object.")
        label = sample.get("label")
        if not isinstance(label, str) or label not in SESSION_LABELS:
            raise HTTPException(status_code=400, detail=f"Unknown label {label!r}.")

        frames = sample.get("frames")
        if not isinstance(frames, list) or not frames:
            raise HTTPException(status_code=400, detail=f"{label} has no frames.")
        if len(frames) > SESSION_MAX_FRAMES:
            raise HTTPException(status_code=413, detail=f"{label} has too many frames.")

        for frame in frames:
            if not isinstance(frame, list) or len(frame) != 63:
                raise HTTPException(status_code=400, detail=f"{label} has a frame that is not 63 numbers.")
            for value in frame:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise HTTPException(status_code=400, detail=f"{label} has a non-numeric landmark.")
                if not math.isfinite(value) or abs(value) > SESSION_MAX_VALUE:
                    raise HTTPException(status_code=400, detail=f"{label} has an out-of-range landmark.")

        counts[label] = counts.get(label, 0) + 1

    size = len(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    if size > SESSION_MAX_BYTES:
        raise HTTPException(status_code=413, detail="That recording is larger than 5 MB.")
    return counts


@app.get("/api/sessions", include_in_schema=False)
def list_sessions(request: Request) -> dict:
    """What has been saved locally, newest first. Local development only."""
    if not _sessions_allowed(request):
        raise HTTPException(status_code=404, detail="Not found")

    log = config.SESSIONS / "log.jsonl"
    entries: list[dict] = []
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                entries.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return {"sessions": list(reversed(entries))}


@app.post("/api/sessions", include_in_schema=False)
async def save_session(body: SessionRequest, request: Request) -> dict:
    """Save an exported recording into data/sessions/. Local development only.

    This is the shortcut that replaces "download the JSON, find it, move it into
    the project": the page posts the same payload it would have downloaded, and
    the file is named by the server. It never runs on Render.
    """
    if not _sessions_allowed(request):
        raise HTTPException(status_code=404, detail="Not found")
    if body.purpose not in SESSION_PURPOSES:
        raise HTTPException(status_code=400, detail=f"Purpose must be one of {SESSION_PURPOSES}.")

    counts = _validate_session(body.payload)
    config.SESSIONS.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    slug = _session_slug(body.note)
    stem = f"{stamp}-{body.purpose}-{slug}"
    path = config.SESSIONS / f"{stem}.json"
    suffix = 2
    while path.exists():
        path = config.SESSIONS / f"{stem}-{suffix}.json"
        suffix += 1

    text = json.dumps(body.payload, indent=2)
    path.write_text(text, encoding="utf-8")
    digest = hashlib.sha1(path.read_bytes()).hexdigest()

    entry = {
        "saved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "file": path.name,
        "purpose": body.purpose,
        "note": body.note,
        "holds": len(body.payload["samples"]),
        "counts": counts,
        "bytes": len(text.encode("utf-8")),
        "sha1": digest,
    }
    with (config.SESSIONS / "log.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\n")

    return {
        "saved": True,
        "file": path.name,
        "path": f"data/sessions/{path.name}",
        "holds": entry["holds"],
        "counts": counts,
        "sha1": digest,
    }


@app.get("/api/health")
def health() -> dict:
    """Health and configuration check. Never returns the key itself."""
    return {
        "ok": True,
        "version": __version__,
        "groq_key_present": bool(config.GROQ_API_KEY),
        "llm_model": config.LLM_MODEL,
        "whisper_model": config.WHISPER_MODEL,
        "normalizer": config.NORMALIZER,
    }


@app.get("/api/config")
def client_config() -> dict:
    """Vocabulary and normalizer version for the browser."""
    return {"version": __version__, **config.public_config()}


@app.get("/api/eval")
def evaluation() -> dict:
    """Every measured number the app is allowed to display.

    Four separate sources, never merged: the dataset hold-out, the project
    owner's webcam recordings, the personal calibration comparison, and the raw
    extraction counts. If a report is missing the key is null and the page says
    so.
    """
    words_ready = (config.ROOT / "data" / "raw" / "asl-signs" / "train.csv").exists()
    words_report = _report("words_report.json")

    # Same reason whether this is the laptop (which has partial data) or the
    # deployment (which has none, because data/ is gitignored): the model was
    # never trained, and that is the fact the page needs to report.
    words_reason = None if words_report else (
        "Kaggle rate-limited the download, so the eight-sign word model was not trained. "
        "Its training data is not part of this deployment."
    )

    return {
        "letters": _report("letters_report.json"),
        "letters_extraction": _report("letters_extract.json"),
        "words": words_report,
        "words_extraction": _report("words_extract.json"),
        "webcam": _report("webcam_report.json"),
        "personal": _report("personal_report.json"),
        "words_status": {
            "train_csv_downloaded": words_ready,
            "reason": words_reason,
        },
    }


@app.post("/api/cleanup")
async def cleanup(body: CleanupRequest) -> dict:
    """Make a fingerspelled letter stream readable. Server-side only."""
    letters = body.letters.strip()
    if not letters:
        raise HTTPException(status_code=400, detail="Nothing has been spelled yet.")

    try:
        return await groq.cleanup_letters(letters)
    except groq.GroqError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error


@app.post("/api/cues")
async def cues_from_speech(body: CueRequest) -> dict:
    """How to show a hearing person's sentence: word signs, or fingerspelling."""
    return cues.cues_for(body.text)


@app.post("/api/transcribe")
async def transcribe(audio: UploadFile = File(...)) -> dict:
    """Speech to text with Whisper. The audio is not stored anywhere."""
    content_type = (audio.content_type or "").split(";")[0].strip().lower()
    if content_type not in AUDIO_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported audio type {content_type or 'unknown'}. Send webm, ogg, wav or mp3.",
        )

    data = await audio.read(MAX_AUDIO_BYTES + 1)
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="That recording is too long. Keep it under a minute.")
    if not data:
        raise HTTPException(status_code=400, detail="The recording was empty.")

    try:
        text = await groq.transcribe(data, audio.filename or "speech.webm", content_type)
    except groq.GroqError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error

    return {"text": text, "model": config.WHISPER_MODEL}


@app.get("/eval/confusion.png", include_in_schema=False)
def letters_confusion() -> FileResponse:
    path = config.EVAL / "letters_confusion.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no confusion matrix has been written yet")
    return FileResponse(path)


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/"])


@app.get("/record", include_in_schema=False)
def record() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/record"])


@app.get("/calibrate", include_in_schema=False)
def calibrate() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/calibrate"])


@app.get("/eval", include_in_schema=False)
def evaluation_page() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/eval"])


@app.get("/talk", include_in_schema=False)
def talk() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/talk"])



# /web/js/*.js, /web/css/*.css and anything vendored under /web/vendor.
app.mount("/web", StaticFiles(directory=config.WEB), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
