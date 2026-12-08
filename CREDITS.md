# Credits and licences

Every licence below was read from the dataset's own Kaggle page metadata on
2026-12-08 (via `GET /api/v1/datasets/view/...`). Where a licence is missing or
ambiguous, that is stated rather than guessed.

## Datasets

### ASL Alphabet — `grassknoted/asl-alphabet`

- Source: <https://www.kaggle.com/datasets/grassknoted/asl-alphabet>
- Kaggle licence field: **GPL 2**
- Contents: ~87,000 images, 200x200, 29 folders (`A`-`Z`, plus `del`,
  `nothing`, `space`), one signer on a clean background.
- Used for: training the static fingerspelling classifier (A-Z, skipping J and Z,
  which require motion).
- Caveat: GPL-2.0 is a *software* licence and the dataset description does not
  mention a licence at all. We record what Kaggle publishes, we do not redistribute
  the images, and we ship only landmark vectors derived from them. If you plan to
  redistribute the images themselves, check with the author first.

### Google — ASL Signs (Isolated Sign Language Recognition) — Kaggle competition `asl-signs`

- Source: <https://www.kaggle.com/competitions/asl-signs>
- Kaggle licence field: **none published** — competition data, governed by the
  competition Rules page (data use restricted to the competition's purposes).
  There is no CC/OSI licence stated anywhere on the page, so none is claimed here.
- Contents: ~94,000 landmark sequences (parquet), 250-word vocabulary, recorded by
  Deaf signers with MediaPipe Holistic. We use hand landmarks only.
- Intended for: the word-sign sequence model. Not trained — the Kaggle download
  was rate-limited and left only four of the eight chosen signs with usable
  counts (see README's Evaluation section). No model weights are derived from
  this dataset in the shipped app.
- Vocabulary note: `help` is **not** in the 250-word vocabulary, and `thank you`
  is stored as the single token `thankyou`. Our chosen eight words are
  `hello, thankyou, please, water, yes, no, sick, wait`.
- Access: requires accepting the competition rules on Kaggle before the API will
  serve the files (otherwise HTTP 403).
- Because the licence is unstated, this project treats the data as
  research/non-commercial, does not redistribute it, and commits only a model
  trained on it.

### Your own recordings

Recorded in this app by the project owner. Two separate sets, never merged:

- `data/webcam/` — the test set. Scored, never fitted.
- `data/calibration/` — the session the personal layer learns from.

Both stay on the owner's machine; not distributed.

## Libraries and models

- [MediaPipe Tasks (Hand Landmarker)](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
  — Apache 2.0. Browser runtime `@mediapipe/tasks-vision` 1.3.0 and the
  `hand_landmarker.task` model (float16).
- [FastAPI](https://fastapi.tiangolo.com/) — MIT.
- [Uvicorn](https://www.uvicorn.org/) — BSD-3-Clause.
- [httpx](https://www.python-httpx.org/) — BSD-3-Clause.
- [python-multipart](https://github.com/Kludex/python-multipart) — Apache 2.0.
- [Groq API](https://console.groq.com/docs/models) — models used:
  `openai/gpt-oss-20b` (gpt-oss-120b available as a fallback) and
  `whisper-large-v3-turbo`.
- Training libraries (Stage 2): PyTorch, NumPy, pandas, scikit-learn, matplotlib —
  BSD/MIT/Apache family, see each project.

## Hosting

- [Render](https://render.com/) free web service — the app is served from
  `sign-language-assistant-o25z.onrender.com`. Requests to Groq are made from
  Render's servers, so audio and letter streams are handled there in transit.
- [GitHub](https://github.com/BenXing11/sign-language-assistant) hosts the source.

## What is committed

Only code, the exported model weights, and the evaluation reports. The raw
images, parquet sequences and webcam recordings stay in the gitignored `data/`
directory and are never redistributed by this repository. The model weights are
derived from the two datasets above and inherit their terms.

## Icons and type

No third-party typefaces or icon sets are bundled; the UI uses the system font
stack and inline SVG.
