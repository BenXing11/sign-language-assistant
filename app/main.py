"""FastAPI app: serves the static frontend and a small JSON API.

Stage 1 had no model and no Groq calls - just the camera pages and the config
handshake so the browser and the backend agree on vocabulary. Stage 2 added the
fingerspelling classifier and the evaluation page that reports how well it
actually did. Stage 4 adds the two server-side Groq calls (cleanup and
transcription); the browser never sees the key.
"""

from __future__ import annotations

import json

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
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


class CleanupRequest(BaseModel):
    letters: str = Field(..., min_length=0, max_length=MAX_LETTERS)


class CueRequest(BaseModel):
    text: str = Field(..., min_length=0, max_length=MAX_LETTERS)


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
