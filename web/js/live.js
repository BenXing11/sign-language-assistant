// The app: camera in, fingerspelled text out.
//
// Three rules keep the transcript readable:
//   * a letter is only committed when the same shape wins several frames in a
//     row, so a hand on its way to the next letter types nothing;
//   * after committing, the same letter is ignored until the hand changes or
//     disappears, so holding one shape does not type "llll";
//   * low-confidence frames are shown as a live guess and never committed.

import { createLandmarker, openCamera, startLoop, describeCameraError } from "./hands.js";
import { createOverlay } from "./draw.js";
import { NORMALIZER, normalizeLandmarks } from "./normalize.js";
import { loadMlp, predictMlp, bestClass } from "./mlp.js";
import { buildPersonalModel, applyPersonal, calibrationRows } from "./personal.js";
import { loadWords, predictWords, bestWord, resampleFrames } from "./words.js";
import { createGate } from "./gate.js";
import { applyCommit, controlAction } from "./controls.js";

const $ = (id) => document.getElementById(id);

const COMMIT_CONFIDENCE = 0.62; // below this, show the guess but never type it
const WORD_MS = 1200;
const WORD_MIN_FRAMES = 8;
const WORD_CONFIDENCE = 0.5;
const CALIBRATION_KEY = "slr-calibration.v1";

const video = $("video");
const overlay = createOverlay($("overlay"), video);
const statusEl = $("stage-status");
const cueEl = $("cue");
const transcriptEl = $("transcript");
const guessEl = $("guess");
const guessConfidenceEl = $("guess-confidence");
const guessFillEl = $("guess-fill");
const guessNoteEl = $("guess-note");
const wordStatusEl = $("word-status");
const wordButton = $("btn-word");
const tidyButton = $("btn-tidy");
const tidiedEl = $("tidied");
const tidiedTextEl = $("tidied-text");
const tidiedNoteEl = $("tidied-note");
const tidiedConfidenceEl = $("tidied-confidence");
const personalTextEl = $("personal-text");
const personalLinkEl = $("personal-link");

const stats = {
  fps: $("stat-fps"),
  hand: $("stat-hand"),
  side: $("stat-side"),
  score: $("stat-score"),
};

const state = {
  config: null,
  letters: null,
  words: null,
  personal: null,
  calibrationRows: [],
  mode: "letters",
  tokens: [],
  capturing: null,
  framesThisSecond: 0,
  secondStartedAt: performance.now(),
};

// The gate owns "when does a shape become a letter"; see web/js/gate.js.
let gate = createGate({ confidence: COMMIT_CONFIDENCE });

/* ------------------------------------------------------------------ chrome */

function setStatus(message, { error = false } = {}) {
  statusEl.textContent = message;
  statusEl.hidden = !message;
  statusEl.dataset.tone = error ? "error" : "info";
}

function flash(text) {
  cueEl.textContent = text;
  cueEl.classList.add("is-on");
  setTimeout(() => cueEl.classList.remove("is-on"), 220);
}

function renderTranscript() {
  // Any edit makes a previous tidy-up stale.
  tidiedEl.hidden = true;

  const text = state.tokens.join("");
  if (!text) {
    transcriptEl.replaceChildren(
      Object.assign(document.createElement("span"), {
        className: "transcript__empty",
        textContent: "Nothing spelled yet.",
      }),
    );
    return;
  }
  transcriptEl.textContent = text;
}

function renderGuess(label, probability, note) {
  guessEl.textContent = label ?? "—";
  guessConfidenceEl.textContent = probability != null ? probability.toFixed(2) : "";
  guessFillEl.style.width = probability != null ? `${Math.round(probability * 100)}%` : "0%";
  guessNoteEl.textContent = note;
}

/** Append text that did not come from the gate: word signs and the buttons. */
function append(text) {
  state.tokens.push(...text);
  renderTranscript();
}

/** Commit what the user spelled. Returns the line shown under the guess.
 *
 * A committed `del` is deliberately not applied: the delete shape is close to
 * ordinary letters on this hand, and the Delete button is always there. See
 * web/js/controls.js for the rule and its tests.
 */
function commitLetter(label) {
  const action = controlAction(label);

  if (action === "blocked") {
    return "That shape reads as delete. Nothing was deleted - use the Delete button.";
  }

  state.tokens = applyCommit(state.tokens, label);
  renderTranscript();
  flash(action === "space" ? "space" : label);
  return action === "space"
    ? "Space added. Change shape to continue."
    : "Added. Change shape to continue.";
}

/* ------------------------------------------------------------------ letters */

function handleLetter(landmarks, now) {
  const vector = normalizeLandmarks(landmarks);
  if (!vector) return;

  let probabilities = predictMlp(state.letters, vector);
  if (state.personal) {
    probabilities = applyPersonal(state.letters.classes, probabilities, state.personal, vector);
  }
  const best = bestClass(state.letters, probabilities);
  if (state.mode !== "letters") return;

  const outcome = gate.frame(best.label, best.probability, now);

  if (outcome.committed) {
    const note = commitLetter(outcome.committed);
    renderGuess(best.label, best.probability, note);
    return;
  }

  if (outcome.state === "unsure") {
    renderGuess(best.label, best.probability, "Not sure yet — hold the shape still.");
  } else if (outcome.state === "locked") {
    renderGuess(best.label, best.probability, "Letter already added. Change shape to continue.");
  } else if (outcome.state === "holding") {
    const left = outcome.remaining;
    renderGuess(
      best.label,
      best.probability,
      `Hold… ${left} more frame${left === 1 ? "" : "s"}`,
    );
  }
}

function handleNoHand(now) {
  if (gate.idle(now) && state.mode === "letters") {
    renderGuess(null, null, "Show a letter to the camera.");
  }
}

/* -------------------------------------------------------------------- words */

function startWordCapture() {
  if (!state.words || state.capturing) return;
  state.capturing = { frames: [], times: [], startedAt: performance.now() };
  wordButton.disabled = true;
  wordStatusEl.textContent = "Recording… hold the sign until it stops.";
  setTimeout(finishWordCapture, WORD_MS);
}

function finishWordCapture() {
  const capture = state.capturing;
  state.capturing = null;
  wordButton.disabled = false;
  if (!capture) return;

  if (capture.frames.length < WORD_MIN_FRAMES) {
    wordStatusEl.textContent =
      `Only ${capture.frames.length} frames with a hand — the sign needs a few more. Try again.`;
    return;
  }

  const sequence = resampleFrames(capture.frames, state.words.frames);
  if (!sequence) {
    wordStatusEl.textContent = "That recording was too short to read. Try again.";
    return;
  }

  const probabilities = predictWords(state.words, sequence);
  const best = bestWord(state.words, probabilities);
  const label = state.config?.words?.find((word) => word.token === best.label)?.label ?? best.label;

  if (best.probability < WORD_CONFIDENCE) {
    wordStatusEl.textContent =
      `Not sure (${Math.round(best.probability * 100)}% for "${label}"). Nothing was added.`;
    return;
  }

  append(`${label} `);
  flash(label);
  wordStatusEl.textContent =
    `Added "${label}" at ${Math.round(best.probability * 100)}% from ${capture.frames.length} frames.`;
}

function setMode(mode) {
  state.mode = mode;
  $("mode-letters").setAttribute("aria-pressed", String(mode === "letters"));
  $("mode-words").setAttribute("aria-pressed", String(mode === "words"));
  $("word-panel").hidden = mode !== "words";
  gate = createGate({ confidence: COMMIT_CONFIDENCE });
  renderGuess(null, null, mode === "letters" ? "Show a letter to the camera." : "Record one sign.");

  if (mode === "words" && !state.words) loadWordsModel();
}

async function loadWordsModel() {
  try {
    state.words = await loadWords("/web/models/words_cnn.json");
    wordStatusEl.textContent = "Ready. Press, then hold the sign until it stops.";
  } catch (error) {
    console.error(error);
    wordStatusEl.textContent = "Word signs are not available in this build. Letters still work.";
  }
}

/* ------------------------------------------------------------------ personal */

function renderPersonal() {
  if (!state.personal) {
    personalTextEl.textContent = "Using the shipped model.";
    personalLinkEl.textContent = "Calibrate your hand";
    personalLinkEl.href = "/calibrate";
    return;
  }
  const corrections = state.personal.corrections ?? {};
  const targets = [...new Set(Object.values(corrections).flat())].sort();
  personalLinkEl.textContent = "Recalibrate";
  personalLinkEl.href = "/calibrate";

  if (!targets.length) {
    personalTextEl.textContent =
      "Your calibration found nothing to fix: the shipped model already reads this hand.";
    return;
  }

  const pairs = targets.map((target) => {
    const wrong = Object.keys(corrections).find((key) => corrections[key].includes(target));
    return `${target} (read as ${wrong})`;
  });
  const noun = targets.length === 1 ? "letter" : "letters";
  personalTextEl.textContent = `Fixing ${targets.length} ${noun} on your hand: ${pairs.join(", ")}.`;
}

function loadCalibration() {
  state.calibrationRows = [];
  let raw = null;
  try {
    raw = localStorage.getItem(CALIBRATION_KEY);
  } catch {
    return;
  }
  if (!raw) {
    state.personal = null;
    return;
  }

  try {
    const parsed = JSON.parse(raw);
    if (parsed.normalizer !== NORMALIZER) {
      console.warn(`calibration used ${parsed.normalizer}, this build uses ${NORMALIZER}`);
      state.personal = null;
      return;
    }
    state.calibrationRows = calibrationRows([{ samples: parsed.samples }]);
    buildPersonal();
  } catch (error) {
    console.error("could not read the saved calibration", error);
    state.personal = null;
  }
}

/** The correction map needs the shipped model, so this waits for it to load. */
function buildPersonal() {
  if (!state.calibrationRows.length || !state.letters) {
    state.personal = null;
    return;
  }
  const predictBase = (vector) => bestClass(state.letters, predictMlp(state.letters, vector)).label;
  state.personal = buildPersonalModel(state.calibrationRows, predictBase);
}

/* -------------------------------------------------------------------- tidy */

async function tidy() {
  const letters = state.tokens.join("").trim();
  if (!letters) {
    setStatus("Spell something first, then make it readable.", { error: true });
    return;
  }

  tidyButton.disabled = true;
  tidiedEl.hidden = false;
  tidiedEl.dataset.tone = "info";
  tidiedTextEl.textContent = "Reading your letters…";
  tidiedConfidenceEl.textContent = "";
  tidiedNoteEl.hidden = true;

  try {
    const response = await fetch("/api/cleanup", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ letters }),
    });
    const body = await response.json().catch(() => ({}));

    if (!response.ok) {
      tidiedEl.dataset.tone = "error";
      tidiedTextEl.textContent = body.detail ?? `Could not tidy the text (HTTP ${response.status}).`;
      return;
    }

    tidiedTextEl.textContent = body.text || letters;
    tidiedConfidenceEl.textContent = body.confidence ? `${body.confidence} confidence` : "";
    if (body.note) {
      tidiedNoteEl.textContent = body.note;
      tidiedNoteEl.hidden = false;
    }
  } catch (error) {
    console.error(error);
    tidiedEl.dataset.tone = "error";
    tidiedTextEl.textContent = "Could not reach the server. Your spelled text is unchanged.";
  } finally {
    tidyButton.disabled = false;
  }
}

/* --------------------------------------------------------------------- boot */

function wireControls() {
  $("btn-space").addEventListener("click", () => append(" "));
  $("btn-delete").addEventListener("click", () => {
    state.tokens.pop();
    renderTranscript();
  });
  $("btn-clear").addEventListener("click", () => {
    state.tokens = [];
    renderTranscript();
  });
  $("mode-letters").addEventListener("click", () => setMode("letters"));
  $("mode-words").addEventListener("click", () => setMode("words"));
  wordButton.addEventListener("click", startWordCapture);
  tidyButton.addEventListener("click", tidy);

  // Calibrating in another tab should take effect here without a reload.
  window.addEventListener("storage", (event) => {
    if (event.key !== CALIBRATION_KEY) return;
    state.personal = null;
    loadCalibration();
    renderPersonal();
  });
}

async function boot() {
  renderTranscript();
  wireControls();
  loadCalibration();
  renderPersonal();

  try {
    state.config = await fetch("/api/config").then((r) => r.json());
  } catch {
    /* labels fall back to the model's own class names */
  }

  try {
    setStatus("Loading the hand model (~8 MB, cached after the first load)…");
    const landmarker = await createLandmarker();

    setStatus("Loading the fingerspelling classifier…");
    state.letters = await loadMlp("/web/models/letters_mlp.json");
    // The saved calibration can only become a correction map once the shipped
    // model is here to read its holds.
    buildPersonal();
    renderPersonal();

    setStatus("Waiting for camera permission…");
    const { stream } = await openCamera(video);
    video.dataset.live = "true";
    setStatus("");
    window.addEventListener("pagehide", () => stream.getTracks().forEach((t) => t.stop()));

    startLoop({
      video,
      landmarker,
      targetFps: 30,
      onResult(result) {
        const hands = result.landmarks ?? [];
        const now = performance.now();
        overlay.draw(hands);

        const category = result.handedness?.[0]?.[0];
        stats.hand.textContent = hands.length ? `${hands.length}` : "none";
        stats.side.textContent = category?.categoryName ?? "—";
        stats.score.textContent = category ? category.score.toFixed(2) : "—";

        state.framesThisSecond += 1;
        if (now - state.secondStartedAt >= 1000) {
          stats.fps.textContent = Math.round(
            (state.framesThisSecond * 1000) / (now - state.secondStartedAt),
          );
          state.framesThisSecond = 0;
          state.secondStartedAt = now;
        }

        if (!hands.length) {
          handleNoHand(now);
          return;
        }

        const hand = hands[0];

        if (state.capturing) {
          const vector = normalizeLandmarks(hand);
          if (vector) {
            state.capturing.frames.push(vector);
            state.capturing.times.push(now);
            wordStatusEl.textContent = `Recording… ${state.capturing.frames.length} frames.`;
          }
        }

        if (state.mode === "letters") handleLetter(hand, now);
      },
    });
  } catch (error) {
    console.error(error);
    setStatus(describeCameraError(error), { error: true });
  }
}

boot();
