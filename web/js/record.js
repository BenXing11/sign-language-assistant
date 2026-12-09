// Recording page: capture labelled landmark holds and hand them back as JSON or
// CSV. Nothing is uploaded. On the local server the JSON is written into
// data/sessions/ as a check take; on the deployed app it downloads instead.
//
// These recordings are scored, never fitted: calibration lives on /calibrate.
// Every letter sample is a short hold (half a second), not one lucky frame, so
// the same gate the app uses can be replayed over it.

import { createLandmarker, openCamera, startLoop, describeCameraError, LANDMARKER_INFO } from "./hands.js";
import { NORMALIZER, normalizeLandmarks } from "./normalize.js";
import { createOverlay } from "./draw.js";
import { saveOrDownload } from "./sessions.js";

const $ = (id) => document.getElementById(id);

const SCHEMA = "slr-samples/1";
const STORE_KEY = "slr-samples.v1";
const WORD_MS = 1200;          // word-sign sequence length
const LETTER_HOLD_MS = 500;    // a letter sample is a short hold, not one frame
const LETTER_MIN_FRAMES = 5;   // fewer and the hand was not really holding
const WORD_MIN_FILL = 0.5;     // keep a sample only if this share of frames had a hand
const LETTER_WAIT_MS = 2500;   // how long to wait for a hand after the countdown
const FRESH_MS = 300;          // a detection older than this is not "the hand right now"
const REST_MS = 800;
const COUNTDOWN_STEP_MS = 700;
const MAX_ATTEMPTS = 3;

const video = $("video");
const overlay = createOverlay($("overlay"), video);
const cueEl = $("cue");

const ui = {
  form: $("record-form"),
  label: $("label-select"),
  count: $("sample-count"),
  next: $("next-letter"),
  lighting: $("tag-lighting"),
  distance: $("tag-distance"),
  note: $("session-note"),
  captureNote: $("capture-note"),
  start: $("start-btn"),
  stop: $("stop-btn"),
  json: $("download-json"),
  csv: $("download-csv"),
  clear: $("clear-btn"),
  progress: $("progress-text"),
  bar: $("progress-bar"),
  counts: $("sample-counts"),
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

/** Newest hand detection, if it is recent enough to represent "now". */
function freshHand(maxAgeMs = FRESH_MS) {
  if (!state.latest) return null;
  if (performance.now() - state.latest.at > maxAgeMs) return null;
  return state.latest;
}

function kindFor(label) {
  if (!state.config) return "letter";
  if (state.config.words.some((w) => w.token === label)) return "word";
  return "letter";
}

function displayLabel(label) {
  return state.config?.words.find((w) => w.token === label)?.label ?? label;
}

/* --------------------------------------------------------------- persistence */

function persist() {
  try {
    localStorage.setItem(STORE_KEY, JSON.stringify({ normalizer: NORMALIZER, samples: state.samples }));
    ui.storage.hidden = true;
  } catch {
    ui.storage.textContent =
      "Browser storage is full. Download the JSON now, then press Clear, or this batch is only in memory.";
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
      ui.storage.textContent = `Saved samples were captured with ${parsed.normalizer}, this build uses ${NORMALIZER}. Clear them before recording.`;
      ui.storage.hidden = false;
      return;
    }
    state.samples = Array.isArray(parsed.samples) ? parsed.samples : [];
  } catch {
    ui.storage.textContent = "Saved samples could not be read and were ignored. Clear to start clean.";
    ui.storage.hidden = false;
  }
}

/* ---------------------------------------------------------------- rendering */

function renderCounts() {
  const totals = new Map();
  for (const sample of state.samples) {
    totals.set(sample.label, (totals.get(sample.label) ?? 0) + 1);
  }

  ui.counts.replaceChildren();
  if (!totals.size) {
    const empty = document.createElement("li");
    empty.className = "chip chip--empty";
    empty.textContent = "No samples yet";
    ui.counts.append(empty);
  } else {
    for (const [label, count] of totals) {
      const chip = document.createElement("li");
      chip.className = "chip";
      chip.innerHTML = `<span class="chip__label"></span><span class="chip__count"></span>`;
      chip.querySelector(".chip__label").textContent = displayLabel(label);
      chip.querySelector(".chip__count").textContent = String(count);
      ui.counts.append(chip);
    }
  }

  const hasSamples = state.samples.length > 0;
  ui.json.disabled = !hasSamples;
  ui.csv.disabled = !hasSamples;
  ui.clear.disabled = !hasSamples;
  $("sample-total").textContent = `${state.samples.length} sample${state.samples.length === 1 ? "" : "s"} stored`;
}

function renderCaptureNote() {
  const label = ui.label.value;
  const kind = kindFor(label);
  ui.captureNote.textContent =
    kind === "word"
      ? `Sequence - ${(WORD_MS / 1000).toFixed(1)} s of signing per sample`
      : "Short hold - half a second, keep the sign still";
}

/** The letter offered by the Next letter button: one step on, wrapping at Y. */
function nextLetterValue() {
  const letters = state.config?.letters ?? [];
  if (!letters.length) return null;
  const index = letters.indexOf(ui.label.value);
  return letters[(index + 1) % letters.length];
}

/** Keep the button honest: it names the letter it would jump to and stops while recording. */
function updateNextLetter() {
  const next = nextLetterValue();
  ui.next.disabled = !next || state.running;
  if (next) ui.next.title = `Next letter: ${next}`;
}

/* ----------------------------------------------------------------- capture */

function buildSample({ label, kind, frames, durationMs, fps }) {
  return {
    id: newId(),
    label,
    kind,
    handedness: state.lastHandLabel,
    capturedAt: new Date().toISOString(),
    durationMs: Math.round(durationMs),
    fps,
    tags: {
      lighting: ui.lighting.value || null,
      distance: ui.distance.value || null,
    },
    frames: frames.map((frame) => frame.vector),
    frameTimesMs: frames.map((frame) => frame.t),
  };
}

async function waitForHand(maxAgeMs = FRESH_MS) {
  const deadline = performance.now() + LETTER_WAIT_MS;
  while (performance.now() < deadline) {
    if (state.stopRequested) return null;
    const hand = freshHand(maxAgeMs);
    if (hand) {
      const vector = normalizeLandmarks(hand.landmarks);
      if (vector) return vector;
    }
    await sleep(50);
  }
  return null;
}

async function captureLetter(label) {
  setCue("Hold still");
  if (!(await waitForHand())) {
    setCue("");
    return null;
  }

  const startedAt = performance.now();
  const frames = [];
  let lastAt = -1;

  while (performance.now() - startedAt < LETTER_HOLD_MS) {
    if (state.stopRequested) break;
    const hand = freshHand(200);
    if (hand && hand.at !== lastAt) {
      lastAt = hand.at;
      const vector = normalizeLandmarks(hand.landmarks);
      if (vector) frames.push({ vector, t: Math.round(performance.now() - startedAt) });
    }
    await sleep(20);
  }
  setCue("");

  if (frames.length < LETTER_MIN_FRAMES) return null;
  const durationMs = frames.at(-1).t - frames[0].t || LETTER_HOLD_MS;
  return buildSample({
    label,
    kind: "letter",
    frames,
    durationMs,
    fps: Math.round((frames.length / durationMs) * 1000),
  });
}

async function captureWord(label) {
  setCue("Sign now");
  const startedAt = performance.now();
  const frames = [];
  let lastAt = -1;

  while (performance.now() - startedAt < WORD_MS) {
    if (state.stopRequested) break;
    const hand = freshHand(200);
    if (hand && hand.at !== lastAt) {
      lastAt = hand.at;
      const vector = normalizeLandmarks(hand.landmarks);
      if (vector) frames.push({ vector, t: Math.round(performance.now() - startedAt) });
    }
    await sleep(35);
  }
  setCue("");

  const expected = (WORD_MS / 1000) * 30;
  if (frames.length < Math.max(6, expected * WORD_MIN_FILL)) return null;

  const durationMs = frames.at(-1).t - frames[0].t || WORD_MS;
  return buildSample({
    label,
    kind: "word",
    frames,
    durationMs,
    fps: Math.round((frames.length / durationMs) * 1000),
  });
}

async function countdown() {
  for (let n = 3; n >= 1; n -= 1) {
    if (state.stopRequested) return false;
    setCue(String(n));
    await sleep(COUNTDOWN_STEP_MS);
  }
  return !state.stopRequested;
}

/* -------------------------------------------------------------------- batch */

async function runBatch() {
  const label = ui.label.value;
  const kind = kindFor(label);
  const total = Math.max(1, Math.min(100, Number(ui.count.value) || 1));

  state.running = true;
  state.stopRequested = false;
  ui.start.disabled = true;
  ui.stop.disabled = false;
  updateNextLetter();
  ui.form.querySelectorAll("select, input").forEach((el) => (el.disabled = true));

  let captured = 0;
  let skipped = 0;

  for (let index = 0; index < total; index += 1) {
    if (state.stopRequested) break;

    setProgress(`Sample ${index + 1} of ${total} · ${displayLabel(label)}`, captured / total);

    let sample = null;
    for (let attempt = 1; attempt <= MAX_ATTEMPTS && !sample && !state.stopRequested; attempt += 1) {
      if (!(await countdown())) break;
      sample = kind === "word" ? await captureWord(label) : await captureLetter(label);
      if (!sample && !state.stopRequested) {
        setCue("No hand — retrying");
        await sleep(400);
        setCue("");
      }
    }

    if (sample) {
      state.samples.push(sample);
      captured += 1;
      persist();
      renderCounts();
    } else if (!state.stopRequested) {
      skipped += 1;
    }

    if (index < total - 1 && !state.stopRequested) await sleep(REST_MS);
  }

  state.running = false;
  ui.start.disabled = false;
  ui.stop.disabled = true;
  ui.form.querySelectorAll("select, input").forEach((el) => (el.disabled = false));
  updateNextLetter();
  setCue("");
  setProgress(
    `${captured} captured${skipped ? ` · ${skipped} skipped (no hand)` : ""} · ${displayLabel(label)}`,
    1,
  );
}

/* ------------------------------------------------------------------ exports */

function stamp() {
  const now = new Date();
  const pad = (n) => String(n).padStart(2, "0");
  return `${now.getFullYear()}${pad(now.getMonth() + 1)}${pad(now.getDate())}-${pad(now.getHours())}${pad(now.getMinutes())}`;
}

function download(filename, text, type) {
  const blob = new Blob([text], { type });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

async function exportJson() {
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

  ui.json.disabled = true;
  setStatus("Saving this take as a check session...");
  const result = await saveOrDownload(payload, `slr-samples-${stamp()}.json`, download, {
    purpose: "check",
    note: ui.note?.value.trim() ?? "",
  });
  ui.json.disabled = !state.samples.length;

  if (result.mode === "saved") {
    setStatus(
      `Saved ${result.saved.holds} holds to ${result.saved.path}. ` +
        "This take is held out: it will be scored, never fitted.",
    );
  } else {
    setStatus(
      "Saved a download instead. Copy it into data/webcam/, or run the app locally to save " +
        "directly into data/sessions/.",
    );
  }
}

function exportCsv() {
  const featureNames = Array.from({ length: 63 }, (_, i) => `f${i}`);
  const header = [
    "sample_id", "label", "kind", "handedness", "captured_at",
    "lighting", "distance", "frame_index", "t_ms", ...featureNames,
  ];

  const rows = [header.join(",")];
  for (const sample of state.samples) {
    sample.frames.forEach((frame, frameIndex) => {
      rows.push([
        sample.id,
        sample.label,
        sample.kind,
        sample.handedness,
        sample.capturedAt,
        sample.tags?.lighting ?? "",
        sample.tags?.distance ?? "",
        frameIndex,
        sample.frameTimesMs?.[frameIndex] ?? "",
        ...frame.map((value) => value.toFixed(5)),
      ].join(","));
    });
  }

  download(`slr-samples-${stamp()}.csv`, rows.join("\r\n"), "text/csv");
}

/* --------------------------------------------------------------------- boot */

function fillLabels(config) {
  ui.label.replaceChildren();

  const addGroup = (title, options) => {
    if (!options.length) return;
    const group = document.createElement("optgroup");
    group.label = title;
    for (const option of options) {
      const el = document.createElement("option");
      el.value = option.value;
      el.textContent = option.text;
      group.append(el);
    }
    ui.label.append(group);
  };

  addGroup(
    "Letters · static",
    config.letters.map((letter) => ({ value: letter, text: letter })),
  );
  addGroup(
    "Word signs · sequence",
    config.words.map((word) => ({ value: word.token, text: word.label })),
  );
  addGroup(
    "Controls · static",
    config.controls.map((control) => ({ value: control, text: control })),
  );

  const unsupported = config.unsupported_letters.join(" and ");
  $("unsupported-note").textContent = `${unsupported} need motion and are left out on purpose.`;
}

async function boot() {
  loadSaved();
  renderCounts();

  try {
    state.config = await fetch("/api/config").then((r) => r.json());
    fillLabels(state.config);
    renderCaptureNote();
    updateNextLetter();
    $("normalizer-note").textContent = state.config.normalizer;
  } catch (error) {
    setStatus("Could not read /api/config. Is the backend running?", { error: true });
    return;
  }

  ui.start.disabled = true;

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
          ? {
              landmarks: hands[0],
              label: category?.categoryName ?? "unknown",
              score: category?.score ?? 0,
              at: performance.now(),
            }
          : null;
      },
    });

    ui.start.disabled = false;
  } catch (error) {
    console.error(error);
    setStatus(describeCameraError(error), { error: true });
  }
}

/* ------------------------------------------------------------------- events */

ui.label.addEventListener("change", () => {
  renderCaptureNote();
  updateNextLetter();
});

ui.next.addEventListener("click", () => {
  const next = nextLetterValue();
  if (!next) return;
  ui.label.value = next;
  renderCaptureNote();
  updateNextLetter();
});

ui.start.addEventListener("click", () => {
  if (state.running) return;
  runBatch().catch((error) => {
    console.error(error);
    state.running = false;
    ui.start.disabled = false;
    setStatus(`Recording stopped: ${error.message}`, { error: true });
  });
});

ui.stop.addEventListener("click", () => {
  state.stopRequested = true;
  setCue("Stopping…");
});

ui.json.addEventListener("click", exportJson);
ui.csv.addEventListener("click", exportCsv);

ui.clear.addEventListener("click", () => {
  if (!confirm(`Delete all ${state.samples.length} stored samples? Download them first if you need them.`)) return;
  state.samples = [];
  try {
    localStorage.removeItem(STORE_KEY);
  } catch {
    /* nothing to do */
  }
  renderCounts();
  setProgress("Cleared", 0);
});

window.addEventListener("beforeunload", (event) => {
  if (state.running) event.preventDefault();
});

boot();
