# Sign Language Assistant

A web app that helps a Deaf signer and a hearing person talk to each other in
both directions: fingerspelling on a webcam becomes text, and speech becomes
signing cues.

**Live: <https://sign-language-assistant-o25z.onrender.com>**

Built for a four-day hackathon. It is a proof of concept, and it says so
everywhere the user can see it.

> **This is an assistive proof of concept, not a replacement for a qualified
> interpreter.** Fingerspelling is not ASL grammar. J and Z need motion and are
> not recognised. Do not rely on it for medical, legal or safety decisions.

## The user story

A Deaf person is at a pharmacy counter. The pharmacist does not sign. The Deaf
person fingerspells into their phone; the app turns that into a sentence the
pharmacist can read. The pharmacist answers out loud; the app transcribes it and
shows how to sign it back, word signs where it knows them and fingerspelling
everywhere else.

The second user is a hearing family member learning to sign, who can check
whether the app reads their hand the same way a Deaf person would.

## What works today

- **`/` — fingerspell.** MediaPipe finds the hand, the classifier reads the
  letter, and a letter is typed only after six agreeing frames at 62%
  confidence. Holding a shape does not repeat it; a passing hand types nothing.
  "Make it readable with Groq" tidies the raw letters into a sentence.
- **`/talk` — speak.** The hearing person records or types a sentence. Whisper
  transcribes it, then every word is shown as a word-sign card or as letter
  chips to fingerspell. In this build word signs are off (no model, see
  Evaluation), so everything is fingerspelled. J and Z are struck through and
  labelled unsupported rather than silently dropped.
- **`/calibrate` — make it your hand.** Click a letter, hold it three times, and
  the app fits a small personal layer in the browser for that handshape. It stops
  after each letter, so you set the pace and only the letter you pick changes.
  A bad hold is removed with **Delete last hold**; clicking a finished letter
  offers to replace it. Nothing is uploaded; the calibration lives in
  `localStorage` and can be exported as JSON.
- **`/record` — collect data.** Batch-record labelled letter frames or 1.2 s
  word-sign sequences, keep them in `localStorage`, export JSON or CSV.
- **`/eval` — show the receipts.** Real measured numbers, a per-letter table, a
  confusion matrix, and a separate webcam card. If a report does not exist the
  page says "not measured" instead of inventing a number.
- **API.** `GET /api/health`, `/api/config`, `/api/eval`; `POST /api/cleanup`
  (letters → sentence), `/api/cues` (sentence → signing cues), `/api/transcribe`
  (audio → text). The endpoints that touch Groq run on the server only, so the
  key never reaches the browser.

## How the AI is used

Four pieces, each doing one job.

1. **Landmarks, not pixels.** `@mediapipe/tasks-vision` 1.3.0 finds 21 hand
   landmarks in the browser. The classifier never sees an image, which keeps the
   model small enough to run on a phone and avoids most background and lighting
   sensitivity that a pixel model would learn.
2. **Normalisation.** `web/js/normalize.js` translates the hand to its wrist and
   scales by the wrist → middle-finger-MCP distance, so position, camera distance
   and hand size drop out. It deliberately does **not** rotate: G/Q and H/U
   differ only by orientation, so de-rotating would delete the signal. The Python
   twin `scripts/normalize.py` is checked against it to 1e-5.
3. **The classifier.** An 18,138-parameter MLP (two hidden ReLU layers), trained
   on 8,129 landmark vectors from the Kaggle ASL Alphabet images, exported as
   `web/models/letters_mlp.json` (388 kB) and run by a short forward pass in
   `web/js/mlp.js`. `web/js/gate.js` owns when a prediction becomes a letter;
   `scripts/test_gate.mjs` covers the ways a fingerspelling app normally breaks.
4. **A personal layer, on device.** The dataset model learned one stranger's
   hand, and on this project's owner it read N as S in five of five samples at
   0.80–0.94 confidence. `/calibrate` records a few holds per letter, turns each
   letter into one centroid in a shrunk, standardised landmark space, and mixes
   that back into the classifier's own probabilities. It only redistributes mass
   the base model already placed on a calibrated letter, and it rejects a frame
   that matches none of them, so a hand it does not recognise falls back to the
   shipped model exactly. `web/js/personal.js`, twin `scripts/personal.py`.
5. **Groq, server-side.** The raw letter stream goes to `openai/gpt-oss-20b`,
   which adds spaces and punctuation and only fixes a letter when the intended
   word is obvious. The cleaned sentence is shown *under* the raw one, so a bad
   correction is visible. `whisper-large-v3-turbo` transcribes speech. The
   mapping from words to signs is **not** an LLM: `app/cues.py` is deterministic,
   because an invented sign would be worse than a spelled word. Both model names
   are environment variables, checked against Groq's model list.

The word-sign branch (1D CNN over 32 frames of 63 landmark numbers, `words.js`,
`test_words_parity.py`) is written and tested for parity, but **no word model is
shipped** — see Evaluation.

## Evaluation

Every number below comes from a real run; the reports are in `eval/` and on
`/eval`. Nothing is a placeholder.

### Letters — Kaggle ASL Alphabet

- Extraction: **8,129 of 10,400 images** produced a hand (78.2%). The rest were
  dropped, not guessed. `N` was the hardest to detect: only 49% of its images
  yielded a hand.
- 26 classes: A–Z without J/Z, plus `space` and `del`. 18,138 parameters.
- Accuracy: train **99.1%**, validation **97.0%**, test **97.5%**; the
  mirrored-left-hand hold-out is **97.2%**.
- Weakest letters: **N 78.6%** (28 test samples), M 89.7%, X 90.6%, I 93.3%.
  Most common mistakes: N↔M, I↔L, P↔Q, T→I.
- **The caveat that matters:** this split is random *within one signer*, and
  consecutive frames are near-duplicates. 97.5% is therefore optimistic. The
  honest test of a new user is the webcam one.

### Webcam — the project owner's own recordings

- **15 holds of N, A and S**, recorded in one session from the laptop camera:
  the shipped model scores **66.7%**, with **N wrong in 5 of 5** — read as S at
  0.80–0.94 confidence. Mean confidence on the wrong answers is 0.96, so the
  failure is confident, not noisy.
- 21 letters are not recorded yet, so this is a diagnostic of the worst letter,
  not a benchmark. `/eval` prints the missing list next to the number.
- To extend it: record at `/record`, export JSON, save it in `data/webcam/`, then
  `python scripts/evaluate_webcam.py`. It writes `eval/webcam_report.json` and
  the evaluation page shows it in its own card, separate from the dataset number.
  These recordings are never used for training.

### Personal calibration

- The layer is fitted on one session and **must be scored on a different
  session**. On the 15 holds above, fitting and scoring on the same session gives
  base 10/15 → personal 15/15, which is memorisation, not a result; the report
  flags that case as leaky and `/eval` refuses to present it as an improvement.
- The safety measurement is the interesting one: fitted on those 15 holds, the
  layer changes **0 of 1,219 predictions** on the Kaggle hold-out, a different
  signer's hand. Every frame is rejected as "none of the calibrated letters", so
  the personal layer cannot damage the general model for anyone else.
- Honest numbers need three sessions: one to diagnose (`data/webcam/`), one to
  calibrate (`data/calibration/`), one to test (a second file in
  `data/webcam/`). `python scripts/evaluate_personal.py` reports base and
  personalised accuracy side by side and keeps the two folders apart.

### Word signs — Kaggle ASL Signs

- **Not trained.** All eight requested signs exist in the 250-word vocabulary,
  each with ~350–390 sequences from 21 signers. Kaggle returned `429` on almost
  every request and the download stalled. The 534 files actually on disk are
  badly unbalanced: `hello` 161, `please` 160, `thankyou` 160, `water` 51,
  `sick` 1, `wait` 1, and **no files for `yes` or `no`**. An eight-sign model
  cannot be trained from that, so the app disables word mode and fingerspells
  everything. That is the agreed fallback.
- Vocabulary facts: `help` is not in the 250-word list, and "thank you" is the
  single token `thankyou`. `/talk` treats "thank you" as one sign.
- The pipeline is ready: `fetch_datasets.py words`, `extract_words.py`,
  `train_words.py`, `test_words_parity.py`.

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
automatically, and a failed build leaves the previous version live.

Keep the Groq key out of the repo and out of the browser: it exists only as a
Render environment variable on the server, and every call is proxied through
`/api/cleanup` or `/api/transcribe`.

## Reproducing the model

```bash
python scripts/fetch_datasets.py letters        # Kaggle dataset download
python scripts/extract_letters.py --per-class 400 --resume
python scripts/train_letters.py                 # writes the JSON model + reports
```

The extractor writes after every class and `--resume` skips finished ones, so a
restart costs one class, not the whole pass. `data/` is gitignored; the exported
model and reports are committed so the deployed app can show real numbers.

## Layout

```
app/            FastAPI
  main.py         pages + API (the Groq key never leaves this process)
  groq.py         the only two Groq calls
  cues.py         words -> word sign / fingerspelling, deterministic
  config.py       vocabulary, normalizer version, model names
web/            vanilla JS frontend, no build step
  js/normalize.js landmarks maths, twin of scripts/normalize.py
  js/mlp.js       exported MLP forward pass
  js/personal.js  per-signer calibration layer, twin of scripts/personal.py
  js/gate.js      when a prediction becomes a typed letter
  js/words.js     word-sign CNN interpreter + resampling
  models/         letters_mlp.json (388 kB); words_cnn.json when trained
scripts/        dataset download, extraction, training, parity and behavioural tests
   personal.py         the calibration maths (Python twin)
   evaluate_webcam.py  scores recordings that were never trained on
   evaluate_personal.py base vs calibrated, on a session the layer never saw
data/           gitignored: raw datasets, extracted landmarks, webcam recordings
eval/           committed reports and confusion matrix: the source of every number
render.yaml     free-tier blueprint kept in sync with the live service
```

## Privacy

- Video never leaves the device. Landmarks are processed in the browser; the
  recorder keeps samples in `localStorage` until the user downloads them.
- Audio is uploaded only when the hearing person stops recording, is sent to
  Groq for transcription, and is not stored by this app.
- No accounts, no analytics, no cookies. Groq's handling of requests is governed
  by their terms, not by this project.

## Tests and checks

```bash
node scripts/test_gate.mjs              # 9 checks: held shapes, flicker, low confidence, repeats
python scripts/test_cues.py            # 13 checks: word signs, thank you, J/Z, digits
python scripts/test_personal.py        # 15 checks: override, rejection, no invented mass
python scripts/test_personal_parity.py # browser and Python fit the same layer
python scripts/test_model_parity.py
python scripts/check_secrets.py
```

`test_model_parity.py` checks the browser forward pass against an independent
NumPy reference (max difference 2.5e-07) and `mlp_model.py` against the same
reference (8.9e-16), with zero argmax drift. `check_secrets.py` scans the
repository for key-shaped strings and fails if it finds one.

## Limitations

- Not ASL grammar. Fingerspelling letters one at a time is a fallback for a
  missing signer, not a language, and it is slow.
- J and Z need motion and are unsupported. Digits and symbols have no class at
  all; `/talk` says so instead of spelling around them.
- The letters model was trained on **one signer on a clean background**. The
  landmark representation reduces the gap, but does not remove it. On this
  project's owner, the shipped model is confidently wrong about N, and the fix is
  calibration, not a better dataset number.
- Calibration is **per browser and per origin**. `localStorage` does not travel
  between the laptop and the deployed site, so a calibration recorded on
  `127.0.0.1` has to be exported and loaded again on the Render URL. It is also
  one person's hand: calibrating on one signer does not help another, and the
  layer is deliberately built so that it does no harm to the shipped model.
- Calibration is scored on whole holds, not single frames, and a session used to
  fit the layer can never be the session used to score it.
- No word-sign model is shipped: the rate-limited download left only four signs
  with usable counts and none for yes/no, so word mode is off and everything is
  fingerspelled.
- The LLM correction can change a letter. The raw stream stays on screen next to
  the cleaned version for exactly that reason.
- Whisper is trained on spoken language, not Deaf speech; strong accents and ASL
  mouthing may transcribe poorly.
- One hand is tracked. Two-handed signs and non-manual markers (face, eyebrows)
  are invisible to it.
- Render's free tier sleeps when idle; the first request after a quiet spell can
  take up to a minute.
- Not for emergencies, medical decisions, legal matters, or anywhere a misread
  sentence could cause harm.

## Credits

See [CREDITS.md](CREDITS.md). Dataset licences are recorded exactly as Kaggle
publishes them, including the cases where no licence is stated. The datasets are
not redistributed here; only the exported model and the reports are committed.
