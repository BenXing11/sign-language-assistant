"""FastAPI app: serves the static frontend and a small JSON API.

Stage 1 has no model and no Groq calls yet - just the camera pages and the
config handshake so the browser and the backend agree on vocabulary.
"""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app import __version__, config

app = FastAPI(title="Sign Language Assistant", version=__version__)

PAGES = {
    "/": "index.html",
    "/record": "record.html",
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


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/"])


@app.get("/record", include_in_schema=False)
def record() -> FileResponse:
    return FileResponse(config.WEB / PAGES["/record"])


# /web/js/*.js, /web/css/*.css and anything vendored under /web/vendor.
app.mount("/web", StaticFiles(directory=config.WEB), name="web")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000, reload=True)
