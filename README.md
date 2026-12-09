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
  them as: *"the shipped model reads your N as S - calibration will fix that."*
  Only a letter the model gets wrong the same way in most holds becomes a
  correction, so a letter it already reads is never touched. Clicking a finished
  letter **adds** holds instead of replacing them, because a drifting handshape
  needs coverage; **Clear letter** removes one letter explicitly and **Delete
  last hold** removes a single bad hold. The calibration lives in `localStorage`
  and is used by the live page immediately.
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
   stranger's hand, and on this project's owner it was confidently wrong about
   six letters: M and N read as S, D as X, Q as P, T as F and V as K, every
   hold. Retraining on one person would be the wrong fix; a small correction is
   enough. `/calibrate` records a few holds per letter and standardises them in a
   shrunk, per-dimension landmark space. Each calibrated letter becomes one
   centroid, and the shipped classifier's reading of those same holds decides the
   map: `S → M`, `S → N`, `X → D`, and so on. A frame is corrected only if it sits
   within a fixed multiple of the typical within-class distance of the target
   centroid, an absolute test that does not care how many letters were
   calibrated. A frame that fails it, or whose base reading is not in the map,
   keeps the shipped distribution exactly. `web/js/personal.js`, twin
   `scripts/personal.py`.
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

- **72 holds covering all 24 letters** (three takes each), recorded from the
  laptop camera in one session and scored by `scripts/evaluate_webcam.py`. The
  shipped model gets **66.7% (48/72)**, mean confidence 0.868.
- The errors are systematic, not noise: D read as X ×3, G as C ×3, M as S ×3,
  N as S ×3, T as F ×3, X as T ×3, H as C ×2, V as U ×2, P as Q, S as A. Six of
  the 24 letters never come out right.
- An earlier 15-hold session on just N, A and S scored the same 66.7%, with N
  wrong in 5 of 5 at 0.80–0.94 confidence, so the failure is confident rather
  than hesitant.
- These recordings are never used for training, and this is the honest number:
  one signer, one camera, one room, one day. `/eval` shows it in its own card,
  separate from the dataset number. To extend it, record a check take at
  `/record` and press **Save check session**: on the local server it lands in
  `data/sessions/`, then `python scripts/session_report.py --layer` scores each
  take on its own. The older path (`export`, copy into `data/webcam/`, run
  `python scripts/evaluate_webcam.py`) still works. Letter samples from this
  build are half-second holds, so the same gate the app uses can be replayed
  over them; the 72-hold take above predates that and is scored by its mean.
- This 72-hold take doubles as the blind test for the layer below, so it was
  recorded after the owner had seen which letters the shipped model misreads.
  Treat 66.7% as this setup's number, not a population estimate; the earlier
  15-hold take, recorded before that feedback, agrees with it.

### Personal calibration

- The layer is fitted on a **separate session** and scored on the 72-hold one
  above. Both sessions cover the alphabet, were recorded 16 minutes apart, and
  share **zero** holds.
- Result: **base 66.7% (48/72) → 79.2% (57/72)**. Nine holds changed, all nine
  from wrong to right, and **none** from right to wrong: D (3, read as X), M (3,
  read as S) and N (3, read as S). The other 21 letters were untouched.
- That is the hold-averaged number. The app types from a live frame stream, so
  the report also replays its gate (six steady frames at 0.62): **43 of 72 holds
  would type the right letter before calibration and 51 after**. Wrong letters
  typed fall from 17 to 8; "nothing typed" rises from 12 to 13. `/eval` prints
  both, because a hold can be right on average and still never produce a letter.
- The correction map learned from the calibration session was `X→D`, `S→{M,N}`,
  `P→Q`, `F→T`, `K→V`.
- This is the second design. The first re-weighted all calibrated letters and
  gave a fixed score to an "other" class. It worked for three letters and broke
  for twenty-four: one fixed score is always outvoted by twenty-four near-tied
  letters, so it overrode a base model that was 99.6% confident and right, and
  changed 197 of 1,219 predictions on the dataset signer. The rejection signal
  had to be an absolute distance, not a competing hypothesis, so the layer was
  rewritten as a correction with a gate. The old version is not on `/eval`; the
  numbers above are the only ones this build claims.
- The gate was fixed at 2.0 before the test session was scored, and the test
  result is flat across a wide stretch: 1.5, 1.75, 2.0, 2.25, 2.5, 3.0 and 4.0 all
  give 57/72 with nothing broken; only 1.0 and 1.25 lose fixes.
- What does move is the other signer. The first dataset hold-out frame is
  rewritten at a gate of 2.25, so the safe band for this calibration is about
  1.5–2.2, and 2.0 sits at its top rather than in the middle. `/eval` prints the
  sweep with an other-signer column so this is visible, not buried.
- It is not a complete fix. 15 holds stay wrong because 12 are confusions the
  calibration session never saw (this hand was read G→C, H→C, V→U and X→T in the
  test take but not in the calibration take), and 3 are T holds that sit at
  1.68–2.01× the allowed distance. Reaching them needs a gate near 4, where nine
  of the other signer's 254 mapped frames are rewritten. That is the trade, and
  it is not worth it.
- The safety measurement: fitted on the owner's calibration session, the layer
  changes **0 of 1,219 predictions** on the Kaggle hold-out, a different signer's
  hand. Every frame is rejected, so the layer cannot damage the general model for
  anyone else.
- Caveats that belong next to the number: one signer, one camera, two takes, same
  day; the owner had already seen the list of misread letters before recording
  the test take, so expectation bias cannot be ruled out; and the correction
  rule and its gate were frozen before the test session was scored. One detail
  changed after scoring: the pre-registered map rule was "any hold disagrees",
  the shipped rule is "most holds". Both were run on the test session and give
  the same 57/72 with nothing broken, because the only extra mapping (A, from a
  single hold of three) never fires. `python scripts/evaluate_personal.py
  --test "data/webcam/24 letters resigned.json"` reproduces the report from the
  calibration session and that take, and `/eval` prints both directions — fixed
  and broken — rather than an average.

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
  project's owner, the shipped model is confidently wrong about six letters, and
  the fix is calibration, not a better dataset number.
- Calibration is **per browser and per origin**. `localStorage` does not travel
  between the laptop and the deployed site, so a calibration recorded on
  `127.0.0.1` has to be exported and loaded again on the Render URL. It is also
  one person's hand: calibrating on one signer does not help another, and the
  layer is deliberately built so that it does no harm to the shipped model.
- Calibration fixes only the confusions it actually saw. On a second take of the
  same hand, G→C and X→T appeared that the calibration session never produced, so
  they stay wrong: **79.2%, not 100%**.
- Calibration is scored on whole holds and also through the typing gate: a hold
  can be right on average and still never gather six steady frames. A session
  used to fit the layer can never be the session used to score it.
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
