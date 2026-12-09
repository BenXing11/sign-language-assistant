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
- **`/calibrate` - make it your hand.** Click a letter, hold it three times, and
  the app runs the shipped classifier over those holds and shows what it reads
  them as. Only a letter the model gets wrong the same way in most holds becomes
  a correction, so a letter it already reads is never touched. **Calibrate only
  with signs you are sure are correct:** a wrong shape teaches the layer the
  wrong shape. Clicking a finished letter **adds** holds instead of replacing
  them, because a drifting handshape needs coverage; **Clear letter** removes one
  letter explicitly and **Delete last hold** removes a single bad hold. The
  calibration lives in `localStorage` and is used by the live page immediately.
- **`/record` - collect a held-out check take.** Batch-record labelled letter
  holds (half a second each) or 1.2 s word-sign sequences, keep them in
  `localStorage`, export JSON or CSV. These are scored, never fitted; calibration
  happens on `/calibrate`.
- **Saving without the download dance.** On the local server both pages write
  the export straight into `data/sessions/` (`POST /api/sessions`), named by the
  server, with a line in `data/sessions/log.jsonl`. `scripts/session_report.py`
  reads them back hold by hold. On Render the endpoint answers 404 and the page
  falls back to a normal file download, so the deployed app is unchanged.
- **`/eval` — show the receipts.** Real measured numbers, a per-letter table, a
  confusion matrix, and a separate webcam card. If a report does not exist the
  page says "not measured" instead of inventing a number.
- **API.** `GET /api/health`, `/api/config`, `/api/eval`; `POST /api/cleanup`
  (letters → sentence), `/api/cues` (sentence → signing cues), `/api/transcribe`
  (audio → text), and `GET`/`POST /api/sessions` (recordings → `data/sessions/`,
  loopback only). The endpoints that touch Groq run on the server only, so the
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
4. **A personal correction layer, on device.** The dataset model learned one
   stranger's hand, so a different hand can land on the wrong side of a decision
   boundary. `/calibrate` records a few holds per letter and standardises them in
   a shrunk, per-dimension landmark space. Each calibrated letter becomes one
   centroid, and the shipped classifier's reading of those same holds decides the
   map. A frame is corrected only if it sits within a fixed multiple of the
   typical within-class distance of the target centroid, an absolute test that
   does not care how many letters were calibrated. A frame that fails it, or
   whose base reading is not in the map, keeps the shipped distribution exactly.
   It is opt-in and off until calibrated. `web/js/personal.js`, twin
   `scripts/personal.py`. **The first take used to evaluate this layer was
   mis-signed; those numbers are retired (see Evaluation). Calibrate only with
   signs you have verified.**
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

### Webcam — two takes with correct one-handed ASL

- **144 holds**, all 24 letters, three per letter per take, recorded on the project
  owner's laptop in two sessions on one day. The shipped model gets **63.9%
  (92/144)**, mean confidence 0.899.
- Per take: **58.3% (42/72)** on the calibration take and **69.4% (50/72)** on a
  separate blind take recorded 50 minutes later. Both are the same hand making
  the same signs; the 11-point gap is take-to-take variance, so neither number
  alone is the whole story.
- The errors are systematic and confident. Six letters fail in **every** hold of
  **both** takes: **G, M, N, P, Q, T**; V fails once. Typical readings are G→P,
  M→E, N→S or E, P→N or M, Q→N, T→S or A. This is the case calibration exists
  for, and the next section says how much of it calibration actually recovers.
- It is not a mirroring or camera-orientation bug: reflecting the landmarks
  scored 56.9%, rotating them ±90° or 180° scored 0–3%, and dropping the depth
  coordinate scored 65.3%. The hand itself is being read, just wrongly.
- **Retired:** the first webcam sessions were recorded with incorrect
  handshapes, so their figures (66.7% and a calibrated 79.2%) measured the
  signing, not the classifier. They are kept in `eval/archive/` with the
  recordings in `data/archive/old-handshapes/`, and are not results.
- Method: `/record`, three holds per letter, **Save check session**,
  `python scripts/evaluate_webcam.py <files>`. The two takes are separate files
  and share no holds. `/eval` reads `eval/webcam_report.json` from this run.

### Personal calibration

- Fitted on the calibration take and scored on the blind take, which share
  **zero** holds (`leaky: false`): **69.4% → 73.6%** hold-averaged. Three holds
  changed, all three fixed, **none** broken.
- Through the live typing gate: **47/72 → 50/72**, wrong letters typed 20 → 17,
  nothing typed unchanged at 5. `/eval` prints both, because a hold can be right
  on average and still never produce a letter.
- Only **X→P** was corrected. The map the calibration take produced was
  `P→{G,X}`, `Q→{H}`, `E→{M,S}`, `S→{N,T}`, `N→{P,Q}`, `I→{Y}`, but on the blind
  take the same letters were read differently: N was S before and E now, P was
  N before and M now, T was S before and A now. A correction only transfers
  where the base error is stable across takes, and most of these are not.
- The gate cannot buy the rest. The sweep is flat from 1.75 to 4.0 at three
  fixes, and at 3.0 it begins rewriting another signer's frames. Within one take
  the layer looks far better — a 3-fold split of the calibration take gives
  58.3% → 91.7% — which is exactly why only the split-by-session number is
  published.
- The safety measurement still holds: fitted on this hand, the layer changes
  **0 of 1,219** predictions on the dataset signer's hold-out.
- Design: per-letter centroids in pooled-variance space, a map only where the
  base model is wrong more often than not, and an absolute distance gate before
  anything is rewritten. `scripts/test_personal.py` and
  `scripts/test_personal_parity.py` cover the maths and the browser port.
- Caveat: one signer, one camera, same day, and the owner knew which letters the
  model misreads before both takes, so expectation bias cannot be ruled out.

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

On this local server the two recording pages can save straight into the project:
press **Save session**, and the file appears in `data/sessions/` with a line in
`data/sessions/log.jsonl`. `python scripts/session_report.py --list` shows what
has arrived, `--report <file>` explains one take hold by hold, and `--layer` fits
the calibration sessions and scores each check take separately. That folder is
gitignored. The endpoint is refused on Render, where the same button downloads a
file instead.

`session_report.py` is for diagnosis. To turn saved takes into the committed
report, point the scorer at them:

```bash
python scripts/evaluate_personal.py \
  --calibration data/sessions/<calibration>.json \
  --test data/sessions/<check>.json
```

That rewrites `eval/personal_report.json`, which `/eval` reads, and refuses to
publish a run whose calibration and test sessions overlap (`leaky`). Keep the
two sessions separate: a layer scored on the take it learned from proves
nothing.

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
  js/controls.js  what a committed space/delete is allowed to do
  js/sessions.js  save a recording to data/sessions/, else download
  js/words.js     word-sign CNN interpreter + resampling
  models/         letters_mlp.json (388 kB); words_cnn.json when trained
scripts/        dataset download, extraction, training, parity and behavioural tests
   personal.py         the calibration maths (Python twin)
   evaluate_webcam.py  scores recordings that were never trained on
   evaluate_personal.py base vs calibrated, on a session the layer never saw
   session_report.py   reads data/sessions/ hold by hold; fits nothing
data/           gitignored: raw datasets, landmarks, recordings, data/sessions/
eval/           committed reports and confusion matrix: the source of every number
render.yaml     free-tier blueprint kept in sync with the live service
```

## Privacy

- Video never leaves the device. Landmarks are processed in the browser and
  kept in `localStorage`; the recorder stores vectors, not images or video.
- On the deployed app, **Save** downloads a JSON file. On the local server it
  posts the same JSON to that same machine, which writes it into
  `data/sessions/`. The endpoint answers 404 to anything that is not a loopback
  request, and Render sets `RENDER=true`, so the public app has no write route.
- Audio is uploaded only when the hearing person stops recording, is sent to
  Groq for transcription, and is not stored by this app.
- No accounts, no analytics, no cookies. Groq's handling of requests is governed
  by their terms, not by this project.

## Tests and checks

```bash
node scripts/test_gate.mjs              # 17 checks: holds, flicker, low confidence, controls
python scripts/test_cues.py            # 13 checks: word signs, thank you, J/Z, digits
python scripts/test_personal.py        # 26 checks: map, gate, multi-target, no invented mass
python scripts/test_personal_parity.py # browser and Python fit the same layer
python scripts/test_model_parity.py
python scripts/test_sessions_api.py    # local save: loopback only, validated payloads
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
  project's owner with correct one-handed signs it reads **63.9%** of holds
  (92/144), and six letters fail every time. Calibration recovers only the
  confusions that repeat across takes: here that is X, and the published result
  moves 69.4% to 73.6% on the blind take.
- Calibration is **per browser and per origin**. `localStorage` does not travel
  between the laptop and the deployed site, so a calibration recorded on
  `127.0.0.1` has to be exported and loaded again on the Render URL. It is also
  one person's hand: calibrating on one signer does not help another, and the
  layer is deliberately built so that it does no harm to the shipped model.
- Calibration fixes only the confusions it actually saw, and only when the
  recorded sign is correct. A wrong shape teaches the wrong correction; that is
  how the first take went wrong. It is scored on whole holds and also through
  the typing gate, and a session used to fit the layer can never be the session
  used to score it. On a second take, even correct signs can be read as a
  different wrong letter, and that error is left alone.
- The delete shape cannot type. The model confuses it with ordinary letters, so
  a committed `del` is blocked and only the Delete button removes text; `space`
  still comes from the hand.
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
