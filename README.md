# Sign Language Assistant

A web app that helps a Deaf signer and a hearing person talk to each other in
both directions: sign to text (webcam, hand landmarks, a classifier, then an LLM
that repairs the noisy letters), and speech to sign (Groq Whisper, shown as text
plus fingerspelling).

**Status: Stage 5 of 6 — live on Render.** Fingerspelling becomes text, and
speech becomes signing cues. Word-sign training is waiting on the Kaggle download
finishing; until it does, the word mode says so and letters are the fallback.

**Live: <https://sign-language-assistant-o25z.onrender.com>** — free tier, so the
first request after an idle spell can take up to a minute.

> **This is an assistive proof of concept, not a replacement for a qualified
> interpreter.** Fingerspelling is not ASL grammar. J and Z need motion and are
> not recognised. Do not rely on it for medical, legal or safety decisions.

## The user story

A Deaf person is at a pharmacy counter. The pharmacist does not sign. The Deaf
person fingerspells onto their phone; the app turns that into a sentence the
pharmacist can read. The pharmacist answers out loud; the app transcribes it and
shows the fingerspelling so the Deaf person can read it back in their language.

The second user is a hearing family member learning to sign, who can check
whether the app reads their hand the same way a Deaf person would.

## What works today

- `GET /` — fingerspell to the webcam and watch letters become text. A letter is
  committed only after six matching frames, so a passing hand types nothing.
  "Make it readable with Groq" tidies the letter stream into a sentence.
- `GET /talk` — the hearing person speaks (Whisper) or types; every word is shown
  either as one of the 8 known word signs or as the letters to fingerspell. J and
  Z are marked unsupported rather than silently dropped.
- `GET /record` — record labelled samples (static letters, short word-sign
  sequences), download them as JSON or CSV, keep them in `localStorage` too.
- `GET /eval` — the real measured numbers for the letters model, plus what the
  webcam test showed. No invented results; missing reports say "not measured".
- `GET /api/health`, `GET /api/config`, `GET /api/eval` — status, vocabulary and
  reports. `POST /api/cleanup`, `/api/cues`, `/api/transcribe` do the Groq work
  server-side, so the key never reaches the browser.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
copy .env.example .env          # then paste your GROQ_API_KEY into .env
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. The webcam needs `https://` or `localhost`; both
paths are covered here, and Render serves HTTPS.

### Deploy

`render.yaml` describes the live service (free plan, Oregon, health check at
`/api/health`, auto-deploy from `main`). Create it with Render → New → Blueprint
and point it at this repo; Render asks for `GROQ_API_KEY` because the blueprint
marks it `sync: false`. Nothing else needs setting. Pushing to `main` redeploys
automatically.

Keep the Groq key out of the repo and out of the browser: it exists only as a
Render environment variable on the server, and every call is proxied through
`/api/cleanup` or `/api/transcribe`.

## Layout

```
app/          FastAPI: static hosting, /api/health, /api/config
web/          vanilla JS frontend (no build step)
  js/normalize.js   landmark maths, must match scripts/normalize.py
scripts/      dataset + training + export tools (Stage 2)
data/         gitignored, downloaded datasets and extracted landmarks
eval/         accuracy, confusion matrix, real-vs-dataset results (Stage 2+)
```

## How the AI is used

_To be filled in at Stage 6: landmark classifier, LLM correction, Whisper._

## Evaluation

_To be filled in from real runs at Stages 2 and 5. No numbers are invented._

## Limitations

- Not ASL grammar. Fingerspelling only, plus a small word-sign vocabulary.
- J and Z are unsupported (they need motion).
- Trained on public datasets from a small number of signers; expect a domain gap
  against your own camera, lighting and skin tone.
- The LLM correction can hallucinate; the raw letter stream is always shown
  next to it.
- Cold start on Render's free tier.

## Credits

See [CREDITS.md](CREDITS.md). Dataset licences are listed there as Kaggle
states them, with the ambiguity flagged rather than guessed away.
