"""Single source of truth for settings and vocabulary.

Everything the frontend and the training scripts need to agree on lives here,
so a label can never drift between the recorder, the model and the UI.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
WEB = ROOT / "web"
# Reports written by the training scripts. Committed, so the deployed app can
# show real numbers instead of a claim.
EVAL = ROOT / "eval"
# Recordings the browser saves back to the project while it runs locally, so the
# owner does not have to download and move files by hand. Gitignored via data/,
# and the endpoint that writes here is disabled on the deployed app.
SESSIONS = ROOT / "data" / "sessions"

load_dotenv(ROOT / ".env")

GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b").strip()
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "whisper-large-v3-turbo").strip()

# Bump this whenever the landmark maths changes. Recorded samples carry the
# version they were captured with, so old and new data never get mixed.
NORMALIZER = "wrist-scale-v1"

# J and Z are drawn with motion, which a single-frame classifier cannot see.
UNSUPPORTED_LETTERS = ("J", "Z")
LETTERS = tuple(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if c not in UNSUPPORTED_LETTERS)

# Words that actually exist in the Kaggle "ASL Signs" vocabulary.
# Checked against sign_to_prediction_index_map.json (250 words):
# "help" is NOT in it, and "thank you" is the single token "thankyou".
WORD_SIGNS = ("hello", "thankyou", "please", "water", "yes", "no", "sick", "wait")

# Human-facing spelling for the tokens above.
WORD_LABELS = {
    "hello": "hello",
    "thankyou": "thank you",
    "please": "please",
    "water": "water",
    "yes": "yes",
    "no": "no",
    "sick": "sick",
    "wait": "wait",
}

# Static control classes the model is trained on, from the ASL Alphabet
# dataset's own folders. "nothing" is deliberately not a class: those images
# contain no hand, the pipeline drops frameless images, and the app produces
# that state itself when no hand is detected.
CONTROL_LABELS = ("space", "del")

LANDMARKER = {
    "package": "@mediapipe/tasks-vision",
    "version": "1.3.0",
    "model": "hand_landmarker.task (float16)",
    "landmarks_per_hand": 21,
}


def public_config() -> dict:
    """Everything the browser may know. Contains no secrets."""
    return {
        "normalizer": NORMALIZER,
        "letters": list(LETTERS),
        "unsupported_letters": list(UNSUPPORTED_LETTERS),
        "words": [
            {"token": token, "label": WORD_LABELS.get(token, token)}
            for token in WORD_SIGNS
        ],
        "controls": list(CONTROL_LABELS),
        "landmarker": LANDMARKER,
        "llm_model": LLM_MODEL,
        "whisper_model": WHISPER_MODEL,
    }
