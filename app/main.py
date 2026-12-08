"""FastAPI app: serves the static frontend and a small JSON API.

Stage 1 had no model and no Groq calls - just the camera pages and the config
handshake so the browser and the backend agree on vocabulary. Stage 2 adds the
fingerspelling classifier and the evaluation page that reports how well it
actually did.
"""

from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__, config

app = FastAPI(title="Sign Language Assistant", version=__version__)

PAGES = {
    "/": "index.html",
    "/record": "record.html",
    "/eval": "eval.html",
}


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

    Three separate sources, never merged: the dataset hold-out, the project
    owner's webcam recordings, and the raw extraction counts. If a report is
    missing the key is null and the page says so.
    """
    words_ready = (config.ROOT / "data" / "raw" / "asl-signs" / "train.csv").exists()
    words_report = _report("words_report.json")

    if words_report:
        words_reason = None
    elif not words_ready:
        words_reason = (
            "The asl-signs competition data is not downloaded on this machine, so the "
            "word-sign model has no training data and was not trained."
        )
    else:
        words_reason = (
            "The asl-signs landmark files are needed before the word-sign model can be "
            "trained; only the index has been downloaded so far."
        )

    return {
        "letters": _report("letters_report.json"),
        "letters_extraction": _report("letters_extract.json"),
        "words": words_report,
        "words_extraction": _report("words_extract.json"),
        "webcam": _report("webcam_report.json"),
        "words_status": {
            "train_csv_downloaded": words_ready,
            "reason": words_reason,
        },
    }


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


@app.get("/eval", include_in_schema=False)
def evaluation_page() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/eval"])



# /web/js/*.js, /web/css/*.css and anything vendored under /web/vendor.
app.mount("/web", StaticFiles(directory=config.WEB), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
