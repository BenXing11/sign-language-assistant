// Calibration: teach the shipped classifier this person's hand.
//
// The dataset model is 97.5% accurate on its own signer and 66.7% on this
// project's owner for the three letters recorded so far, with N read as S every
// time. The fix is not a bigger model, it is five minutes of this hand.
//
// One hold = one saved sample, holding the letter for about half a second; the
// burst inside it gives the layer a little natural jitter. Samples stay in this
// browser (localStorage) and are turned into the personal layer on load, so the
// live page can use them immediately. Nothing is uploaded.

import { createLandmarker, openCamera, startLoop, describeCameraError, LANDMARKER_INFO } from "./hands.js";
import { NORMALIZER, normalizeLandmarks } from "./normalize.js";
import { createOverlay } from "./draw.js";
import { buildPersonalModel, calibrationRows } from "./personal.js";

const $ = (id) => document.getElementById(id);

const SCHEMA = "slr-samples/1";
const STORE_KEY = "slr-calibration.v1";

const BURST_MS = 600; // how long one hold is recorded for
const BURST_MIN_FRAMES = 6; // fewer than this and the hand was not really holding
const SETTLE_MS = 350; // let the new handshape land before sampling it
const WAIT_MS = 2500; // how long to wait for a hand before asking for a retry
const FRESH_MS = 300; // a detection older than this is not "the hand right now"
const HOLD_REST_MS = 900; // beat between holds, so the letter can change
const LETTER_REST_MS = 500;
const MAX_ATTEMPTS = 2;

const video = $("video");
const overlay = createOverlay($("overlay"), video);
const cueEl = $("cue");

const ui = {
  grid: $("letters-grid"),
  total: $("calibrate-total"),
  target: $("target-float"),
  targetLetter: $("target-letter"),
  targetHold: $("target-hold"),
  holds: $("holds-select"),
  importFile: $("import-file"),
  start: $("start-btn"),
  stop: $("stop-btn"),
  skip: $("skip-btn"),
  json: $("download-json"),
  clear: $("clear-btn"),
  progress: $("progress-text"),
  bar: $("progress-bar"),
  storage: $("storage-warning"),
  status: $("stage-status"),
  hand: $("stat-hand"),
};

const state = {
  config: null,
  samples: [],
  latest: null,
  lastHandLabel: "unknown",
  running: false,
  stopRequested: false,
  skipRequested: false,
  current: null,
  ready: false,
};

/* ------------------------------------------------------------------ helpers */

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

function setStatus(message, { error = false } = {}) {
  ui.status.textContent = message;
  ui.status.hidden = !message;
  ui.status.dataset.tone = error ? "error" : "info";
}

function setCue(text) {
  cueEl.textContent = text;
  cueEl.classList.toggle("is-on", Boolean(text));
}

function setProgress(text, ratio = null) {
  ui.progress.textContent = text;
  if (ratio === null) {
    ui.bar.style.width = "0%";
    ui.bar.parentElement.removeAttribute("aria-valuenow");
    return;
  }
  const percent = Math.round(Math.max(0, Math.min(1, ratio)) * 100);
  ui.bar.style.width = `${percent}%`;
  ui.bar.parentElement.setAttribute("aria-valuenow", String(percent));
}

function newId() {
  if (crypto.randomUUID) return crypto.randomUUID();
  return Math.random().toString(36).slice(2, 10);
}

function freshHand(maxAgeMs = FRESH_MS) {
  if (!state.latest) return null;
  if (performance.now() - state.latest.at > maxAgeMs) return null;
  return state.latest;
}

function letters() {
  return state.config?.letters ?? "ABCDEFGHIKLMNOPQRSTUVWXY".split("");
}

function holdsPerLetter() {
  return Math.max(1, Math.min(6, Number(ui.holds.value) || 3));
}

/** Holds recorded for each letter so far. */
function counts() {
  const totals = new Map();
  for (const sample of state.samples) {
    totals.set(sample.label, (totals.get(sample.label) ?? 0) + 1);
  }
  return totals;
}

/* -------------------------------------------------------------- persistence */

function persist() {
  try {
    localStorage.setItem(
      STORE_KEY,
      JSON.stringify({ normalizer: NORMALIZER, savedAt: new Date().toISOString(), samples: state.samples }),
    );
    ui.storage.hidden = true;
  } catch {
    ui.storage.textContent =
      "Browser storage is full. Download the JSON now, then press Clear, or this calibration is only in memory.";
    ui.storage.hidden = false;
  }
}

function loadSaved() {
  let raw = null;
  try {
    raw = localStorage.getItem(STORE_KEY);
  } catch {
    return;
  }
  if (!raw) return;

  try {
    const parsed = JSON.parse(raw);
    if (parsed.normalizer !== NORMALIZER) {
      ui.storage.textContent = `Saved calibration used ${parsed.normalizer}, this build uses ${NORMALIZER}. Record again.`;
      ui.storage.hidden = false;
      return;
    }
    state.samples = Array.isArray(parsed.samples) ? parsed.samples : [];
  } catch {
    ui.storage.textContent = "Saved calibration could not be read and was ignored.";
    ui.storage.hidden = false;
  }
}

/* ----------------------------------------------------------------- rendering */

function renderGrid() {
  const totals = counts();
  const target = holdsPerLetter();

  ui.grid.replaceChildren();
  let done = 0;

  for (const letter of letters()) {
    const count = totals.get(letter) ?? 0;
    const item = document.createElement("li");
    item.textContent = letter;
    let itemState = "todo";
    if (letter === state.current) itemState = "current";
    else if (count >= target) itemState = "done";
    else if (count) itemState = "partial";
    item.dataset.state = itemState;
    if (count >= target) done += 1;
    ui.grid.append(item);
  }

  ui.total.textContent = `${done} of ${letters().length}`;
  const hasSamples = state.samples.length > 0;
  ui.json.disabled = !hasSamples || state.running;
  ui.clear.disabled = !hasSamples || state.running;
}

function renderSummary() {
  const totals = counts();
  const target = holdsPerLetter();
  const parts = [];
  for (const letter of letters()) {
    const count = totals.get(letter) ?? 0;
    if (count) parts.push(`${letter} ${Math.min(count, target)}/${target}`);
  }

  if (!parts.length) {
    setProgress("Nothing recorded yet");
    return;
  }

  setProgress(
    `${state.samples.length} holds · ${parts.length} of ${letters().length} letters · ${parts.join(" · ")}`,
    parts.length / letters().length,
  );
}

function setTarget(letter, holdIndex) {
  state.current = letter;
  if (!letter) {
    ui.target.hidden = true;
  } else {
    ui.target.hidden = false;
    ui.targetLetter.textContent = letter;
    ui.targetHold.textContent = `Hold ${holdIndex + 1} of ${holdsPerLetter()}`;
  }
  renderGrid();
}

/* ------------------------------------------------------------------- capture */

async function captureHold(label) {
  const deadline = performance.now() + WAIT_MS;
  while (performance.now() < deadline) {
    if (state.stopRequested) return null;
    if (freshHand()) break;
    await sleep(50);
  }
  if (!freshHand()) return null;

  // The previous letter may still be leaving the hand: sample only once the new
  // shape has had a moment to settle.
  await sleep(SETTLE_MS);
  if (state.stopRequested || !freshHand()) return null;

  setCue("Hold");
  const started = performance.now();
  const frames = [];
  const times = [];
  let lastAt = -1;

  while (performance.now() - started < BURST_MS) {
    if (state.stopRequested) break;
    const hand = freshHand(200);
    if (hand && hand.at !== lastAt) {
      lastAt = hand.at;
      const vector = normalizeLandmarks(hand.landmarks);
      if (vector) {
        frames.push(vector);
        times.push(Math.round(hand.at - started));
      }
    }
    await sleep(20);
  }
  setCue("");

  if (frames.length < BURST_MIN_FRAMES) return null;
  const durationMs = times.at(-1) - times[0] || BURST_MS;

  return {
    id: newId(),
    label,
    kind: "letter",
    handedness: state.lastHandLabel,
    capturedAt: new Date().toISOString(),
    durationMs: Math.round(durationMs),
    fps: Math.round((frames.length / durationMs) * 1000),
    tags: { lighting: null, distance: null },
    frames,
    frameTimesMs: times,
  };
}

/* --------------------------------------------------------------------- run */

function setRunning(running) {
  state.running = running;
  ui.start.disabled = running || !state.ready;
  ui.stop.disabled = !running;
  ui.skip.disabled = !running;
  ui.holds.disabled = running;
  ui.importFile.disabled = running;
  ui.start.textContent = running ? "Calibrating…" : state.samples.length ? "Continue calibration" : "Start calibration";
}

async function runCalibration() {
  const target = holdsPerLetter();
  const totals = counts();
  const queue = letters().filter((letter) => (totals.get(letter) ?? 0) < target);
  const planned = queue.reduce((total, letter) => total + (target - (totals.get(letter) ?? 0)), 0);
  const startCount = state.samples.length;

  if (!queue.length) {
    setStatus("Every letter already has enough holds. Clear or raise the holds to record more.");
    return;
  }

  state.stopRequested = false;
  state.skipRequested = false;
  setRunning(true);
  setStatus("");

  for (const label of queue) {
    if (state.stopRequested) break;

    const already = counts().get(label) ?? 0;
    for (let hold = already; hold < target; hold += 1) {
      if (state.stopRequested || state.skipRequested) break;

      setTarget(label, hold);
      setProgress(
        `${label} · hold ${hold + 1} of ${target}`,
        planned ? (state.samples.length - startCount) / planned : 0,
      );

      let sample = null;
      for (let attempt = 1; attempt <= MAX_ATTEMPTS && !sample && !state.stopRequested; attempt += 1) {
        sample = await captureHold(label);
        if (!sample && !state.stopRequested) {
          setCue("No hand — retrying");
          await sleep(600);
          setCue("");
        }
      }

      if (sample) {
        state.samples.push(sample);
        persist();
        renderGrid();
        renderSummary();
        setCue("Got it");
        await sleep(450);
        setCue("");
      }
      await sleep(HOLD_REST_MS);
    }

    state.skipRequested = false;
    setCue("");
    await sleep(LETTER_REST_MS);
  }

  const stopped = state.stopRequested;
  state.current = null;
  setTarget(null);
  setRunning(false);
  setCue("");

  if (stopped) {
    renderSummary();
    setStatus("Stopped. Press Continue calibration to pick up where you left off.");
    return;
  }

  const layer = buildLayer();
  const covered = layer?.classes.length ?? 0;
  renderSummary();
  setStatus(
    covered
      ? `Calibrated ${covered} letters from ${state.samples.length} holds. The live page now uses your hand.`
      : `Recorded ${state.samples.length} holds. At least two letters need two holds each before the layer can help.`,
  );
}

function buildLayer() {
  if (!state.samples.length) return null;
  try {
    return buildPersonalModel(calibrationRows([{ samples: state.samples }]));
  } catch (error) {
    console.error(error);
    return null;
  }
}

/* ------------------------------------------------------------------ exports */

function stamp() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`;
}

function exportJson() {
  const payload = {
    schema: SCHEMA,
    createdAt: new Date().toISOString(),
    normalizer: NORMALIZER,
    landmarker: LANDMARKER_INFO,
    appVersion: state.config?.version ?? null,
    vocabulary: {
      letters: state.config?.letters ?? [],
      words: state.config?.words ?? [],
      controls: state.config?.controls ?? [],
    },
    samples: state.samples,
  };

  const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `slr-calibration-${stamp()}.json`;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function importJson(file) {
  if (!file) return;
  let payload;
  try {
    payload = JSON.parse(await file.text());
  } catch {
    setStatus("That file is not valid JSON.", { error: true });
    return;
  }
  if (payload.schema !== SCHEMA) {
    setStatus(`That file is ${payload.schema ?? "unlabelled"}, not a ${SCHEMA} recording.`, { error: true });
    return;
  }
  if (payload.normalizer !== NORMALIZER) {
    setStatus(`That file used ${payload.normalizer}; this build needs ${NORMALIZER}.`, { error: true });
    return;
  }
  if (!Array.isArray(payload.samples) || !payload.samples.length) {
    setStatus("That file has no samples in it.", { error: true });
    return;
  }
  if (state.samples.length && !confirm(`Replace the ${state.samples.length} holds in this browser with the ${payload.samples.length} in that file?`)) {
    return;
  }

  state.samples = payload.samples;
  persist();
  renderGrid();
  renderSummary();
  const layer = buildLayer();
  setStatus(
    layer
      ? `Loaded ${payload.samples.length} holds covering ${layer.classes.length} letters.`
      : `Loaded ${payload.samples.length} holds, but they do not cover enough letters to help yet.`,
  );
}

/* --------------------------------------------------------------------- boot */

async function boot() {
  loadSaved();
  renderGrid();
  renderSummary();
  setRunning(false);

  try {
    state.config = await fetch("/api/config").then((r) => r.json());
    $("normalizer-note").textContent = state.config.normalizer;
  } catch {
    setStatus("Could not read /api/config. Is the backend running?", { error: true });
    return;
  }

  renderGrid();
  renderSummary();

  try {
    setStatus("Loading the hand model (~8 MB, cached after the first load)…");
    const landmarker = await createLandmarker();

    setStatus("Waiting for camera permission…");
    const { stream } = await openCamera(video, { width: 960, height: 720 });
    video.dataset.live = "true";
    setStatus("");
    window.addEventListener("pagehide", () => stream.getTracks().forEach((t) => t.stop()));

    startLoop({
      video,
      landmarker,
      targetFps: 30,
      onResult(result) {
        const hands = result.landmarks ?? [];
        overlay.draw(hands);

        const category = result.handedness?.[0]?.[0];
        ui.hand.textContent = hands.length ? (category?.score ?? 0).toFixed(2) : "none";
        if (category?.categoryName) state.lastHandLabel = category.categoryName;

        state.latest = hands.length
          ? { landmarks: hands[0], label: category?.categoryName ?? "unknown", score: category?.score ?? 0, at: performance.now() }
          : null;
      },
    });

    state.ready = true;
    setRunning(false);
  } catch (error) {
    console.error(error);
    setStatus(describeCameraError(error), { error: true });
  }
}

/* ------------------------------------------------------------------- events */

ui.start.addEventListener("click", () => {
  if (state.running) return;
  runCalibration().catch((error) => {
    console.error(error);
    state.running = false;
    setRunning(false);
    setStatus(`Calibration stopped: ${error.message}`, { error: true });
  });
});

ui.stop.addEventListener("click", () => {
  state.stopRequested = true;
  setCue("Stopping…");
});

ui.skip.addEventListener("click", () => {
  state.skipRequested = true;
  setCue("Skipping…");
});

ui.holds.addEventListener("change", () => {
  renderGrid();
  renderSummary();
});

ui.json.addEventListener("click", exportJson);

ui.importFile.addEventListener("change", (event) => {
  importJson(event.target.files?.[0]);
  event.target.value = "";
});

ui.clear.addEventListener("click", () => {
  if (!confirm(`Delete all ${state.samples.length} calibration holds? Download them first if you need them.`)) return;
  state.samples = [];
  try {
    localStorage.removeItem(STORE_KEY);
  } catch {
    /* nothing to do */
  }
  renderGrid();
  renderSummary();
  setStatus("Calibration cleared. The live page is back to the shipped model.");
});

window.addEventListener("beforeunload", (event) => {
  if (state.running) event.preventDefault();
});

boot();
