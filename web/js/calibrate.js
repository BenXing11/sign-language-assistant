// Calibration: teach the shipped classifier this person's hand.
//
// The dataset model learned one stranger's hand. A different hand can land on
// the wrong side of a decision boundary, always the same way. Calibrate only
// with signs you have verified: a wrong shape teaches the layer the wrong shape,
// which is what happened to the first take this project measured.
//
// One click = one letter. It adds a few holds for that letter, then stops, so
// the target only changes when the user clicks the next letter. Auto-advancing
// read as a race: the next letter appeared while the hand was still in the old
// shape. Clicking a finished letter adds more holds rather than replacing them,
// because posture drift is exactly what the extra holds are for.
//
// One hold = one saved sample, holding the letter for about half a second; the
// burst inside it gives the layer a little natural jitter. Samples stay in this
// browser (localStorage) and are turned into the personal layer on load, so the
// live page can use them immediately. On the local server the export is also
// written into data/sessions/, so the owner never has to move files by hand;
// the deployed app falls back to a normal download.

import { createLandmarker, openCamera, startLoop, describeCameraError, LANDMARKER_INFO } from "./hands.js";
import { NORMALIZER, normalizeLandmarks } from "./normalize.js";
import { createOverlay } from "./draw.js";
import { loadMlp, predictMlp, bestClass } from "./mlp.js";
import { buildPersonalModel, calibrationRows } from "./personal.js";
import { saveOrDownload } from "./sessions.js";

const $ = (id) => document.getElementById(id);

const SCHEMA = "slr-samples/1";
const STORE_KEY = "slr-calibration.v1";

const BURST_MS = 600; // how long one hold is recorded for
const BURST_MIN_FRAMES = 6; // fewer than this and the hand was not really holding
const SETTLE_MS = 350; // let the new handshape land before sampling it
const WAIT_MS = 2500; // how long to wait for a hand before asking for a retry
const FRESH_MS = 300; // a detection older than this is not "the hand right now"
const HOLD_REST_MS = 900; // beat between holds, so the letter can change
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
  hint: $("letter-hint"),
  stop: $("stop-btn"),
  undo: $("undo-btn"),
  remove: $("remove-letter"),
  removeBtn: $("remove-letter-btn"),
  note: $("session-note"),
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
  letters: null,
  samples: [],
  latest: null,
  lastHandLabel: "unknown",
  running: false,
  stopRequested: false,
  current: null,
  ready: false,
  buttons: new Map(),
  gridKey: "",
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

/** Built once per letter list, so a running capture never destroys the buttons
 *  under the pointer or the keyboard focus. */
function buildGrid() {
  ui.grid.replaceChildren();
  state.buttons = new Map();
  state.gridKey = letters().join("");

  for (const letter of letters()) {
    const button = document.createElement("button");
    button.type = "button";
    const name = document.createElement("span");
    name.className = "letter-button__letter";
    name.textContent = letter;
    const count = document.createElement("span");
    count.className = "letter-button__count";
    count.setAttribute("aria-hidden", "true");
    button.append(name, count);
    button.addEventListener("click", () => {
      runLetter(letter).catch(fail);
    });
    ui.grid.append(button);
    state.buttons.set(letter, button);
  }
}

function renderGrid() {
  if (letters().join("") !== state.gridKey) buildGrid();
  updateGrid();
}

function updateGrid() {
  const totals = counts();
  const target = holdsPerLetter();
  let done = 0;

  for (const [letter, button] of state.buttons) {
    const count = totals.get(letter) ?? 0;
    let itemState = "todo";
    if (letter === state.current) itemState = "current";
    else if (count >= target) itemState = "done";
    else if (count) itemState = "partial";
    button.dataset.state = itemState;
    button.disabled = state.running || !state.ready;
    button.setAttribute("aria-label", `${letter}: ${count} hold${count === 1 ? "" : "s"}`);
    const badge = button.querySelector(".letter-button__count");
    if (badge) badge.textContent = count ? String(count) : "";
    if (count >= target) done += 1;
  }

  ui.total.textContent = `${done} of ${letters().length}`;
  ui.hint.textContent = state.ready
    ? `Click a letter to add ${target} holds. It stops after that letter; a finished letter adds more.`
    : "Click a letter once the camera is ready.";

  renderRemoveOptions();

  const hasSamples = state.samples.length > 0;
  const last = state.samples.at(-1);
  ui.undo.disabled = !hasSamples || state.running;
  ui.undo.textContent = last ? `Delete last hold: ${last.label}` : "Delete last hold";
  ui.json.disabled = !hasSamples || state.running;
  ui.clear.disabled = !hasSamples || state.running;
}

/** The letters that have holds, so removing one is explicit rather than a
 *  side effect of clicking it again. */
function renderRemoveOptions() {
  if (!ui.remove) return;
  const totals = counts();
  const chosen = ui.remove.value;
  ui.remove.replaceChildren(new Option("Choose a letter", ""));

  for (const letter of [...totals.keys()].sort()) {
    ui.remove.append(new Option(`${letter} (${totals.get(letter)} holds)`, letter));
  }

  const stillThere = totals.has(chosen);
  ui.remove.value = stillThere ? chosen : "";
  ui.remove.disabled = state.running || totals.size === 0;
  if (ui.removeBtn) ui.removeBtn.disabled = state.running || !ui.remove.value;
}

function renderSummary() {
  const totals = counts();
  const target = holdsPerLetter();
  const started = letters().filter((letter) => (totals.get(letter) ?? 0) > 0).length;
  const done = letters().filter((letter) => (totals.get(letter) ?? 0) >= target).length;

  if (!started) {
    setProgress("Nothing recorded yet");
    return;
  }

  // What the shipped model does with this hand so far. The map only contains
  // letters it reads wrong in most holds, so this is the same rule the live page
  // applies, printed while the user is still recording.
  const layer = buildLayer();
  let note = "";
  if (layer && state.letters) {
    const pairs = [];
    for (const [wrong, targets] of Object.entries(layer.corrections)) {
      for (const letter of targets) pairs.push(`${letter} (from ${wrong})`);
    }
    note = pairs.length
      ? ` · fixing ${pairs.join(", ")}`
      : " · the shipped model already reads this hand";
  }

  setProgress(
    `${state.samples.length} holds · ${done} of ${letters().length} letters done${note}`,
    started / letters().length,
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
  ui.stop.disabled = !running;
  ui.holds.disabled = running;
  ui.importFile.disabled = running;
  renderGrid();
}

function fail(error) {
  console.error(error);
  state.running = false;
  state.current = null;
  setTarget(null);
  setRunning(false);
  setCue("");
  setStatus(`Recording stopped: ${error.message}`, { error: true });
}

/**
 * Record the handful of holds for one letter, then stop. The user picks every
 * letter by hand: auto-advancing read as a race, because the next letter
 * appeared while their hand was still in the previous shape.
 */
async function runLetter(label) {
  if (state.running) return;
  if (!state.ready) {
    setStatus("The camera is still starting. Give it a moment.", { error: true });
    return;
  }

  const target = holdsPerLetter();
  const already = counts().get(label) ?? 0;

  state.stopRequested = false;
  setRunning(true);
  setStatus(
    already
      ? `Adding ${target} holds to the ${already} already recorded for ${label}.`
      : "",
  );
  let recorded = 0;

  for (let hold = 0; hold < target; hold += 1) {
    if (state.stopRequested) break;

    setTarget(label, hold);
    setProgress(
      `${label} · hold ${hold + 1} of ${target}${already ? ` (${already} already saved)` : ""}`,
      hold / target,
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
      recorded += 1;
      persist();
      renderGrid();
      renderSummary();
      setCue("Got it");
      await sleep(450);
      setCue("");
    }
    await sleep(HOLD_REST_MS);
  }

  const stopped = state.stopRequested;
  state.current = null;
  setTarget(null);
  setRunning(false);
  setCue("");

  const total = counts().get(label) ?? 0;
  renderSummary();

  if (stopped) {
    setStatus(
      `Stopped. ${label} has ${total} hold${total === 1 ? "" : "s"}; click ${label} again to add more.`,
    );
    return;
  }

  if (total < target) {
    setStatus(
      recorded === 0
        ? `No hand was seen for ${label}, so nothing was saved. Click ${label} to try again.`
        : `Saved ${recorded} hold${recorded === 1 ? "" : "s"} for ${label}, which now has ${total}. ` +
            `Click ${label} again to add the rest, or pick another letter.`,
    );
    return;
  }

  const reading = shippedReads(label);
  if (!state.letters) {
    setStatus(
      `${label} is done with ${total} holds. The classifier did not load, so I cannot check ` +
        "how the shipped model reads it.",
    );
    return;
  }
  if (reading && reading.label === label) {
    setStatus(
      `${label} is done with ${total} holds. The shipped model already reads your ${label} ` +
        "correctly, so there is nothing to correct. Click the next letter.",
    );
    return;
  }
  if (reading && reading.count * 2 > reading.holds) {
    setStatus(
      `${label} is done with ${total} holds. The shipped model reads your ${label} as ` +
        `${reading.label}. If you are sure this is your ${label}, calibration can fix that; ` +
        "otherwise check the shape first. Click the next letter.",
    );
    return;
  }
  setStatus(
    `${label} is done with ${total} holds. The shipped model's readings of it are mixed, so ` +
      "this letter is left alone. Click the next letter.",
  );
}

function deleteLastHold() {
  if (state.running || !state.samples.length) return;
  const removed = state.samples.pop();
  persist();
  renderGrid();
  renderSummary();

  const target = holdsPerLetter();
  const total = counts().get(removed.label) ?? 0;
  setStatus(
    total
      ? `Deleted the last ${removed.label} hold. ${removed.label} now has ` +
          `${Math.min(total, target)} of ${target}.`
      : `Deleted the last ${removed.label} hold. ${removed.label} has none now; click it to record it.`,
  );
}

/** What the shipped model reads this letter's holds as, by majority. */
function shippedReads(label) {
  if (!state.letters) return null;
  const rows = calibrationRows([
    { samples: state.samples.filter((sample) => sample.label === label) },
  ]);
  if (!rows.length) return null;

  const counts = new Map();
  for (const row of rows) {
    const top = bestClass(state.letters, predictMlp(state.letters, row.vector)).label;
    counts.set(top, (counts.get(top) ?? 0) + 1);
  }
  let best = null;
  let count = 0;
  for (const [candidate, tally] of counts) {
    if (tally > count) {
      best = candidate;
      count = tally;
    }
  }
  return { label: best, count, holds: rows.length };
}

function buildLayer() {
  if (!state.samples.length) return null;
  try {
    const rows = calibrationRows([{ samples: state.samples }]);
    const predictBase = state.letters
      ? (vector) => bestClass(state.letters, predictMlp(state.letters, vector)).label
      : null;
    return buildPersonalModel(rows, predictBase);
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
  setStatus("Saving the calibration...");
  const result = await saveOrDownload(
    payload,
    `slr-calibration-${stamp()}.json`,
    download,
    { purpose: "calibration", note: ui.note?.value.trim() ?? "" },
  );
  ui.json.disabled = !state.samples.length || state.running;

  if (result.mode === "saved") {
    setStatus(
      `Saved ${result.saved.holds} holds to the project: ${result.saved.path}. ` +
        "The live page already uses them from this browser.",
    );
  } else {
    setStatus(
      "Saved a download instead: the local save endpoint is not available on this deployment.",
    );
  }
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
  if (!state.letters) {
    setStatus(
      `Loaded ${payload.samples.length} holds. The classifier is not loaded here, so corrections ` +
        "are off until it is.",
    );
    return;
  }
  const targets = layer ? new Set(Object.values(layer.corrections).flat()).size : 0;
  setStatus(
    layer
      ? `Loaded ${payload.samples.length} holds covering ${layer.classes.length} letters. ` +
          `The shipped model misreads ${targets} of them; those are corrected now.`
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

  // The correction map is made by running the shipped model over the holds, so
  // this page needs the classifier too. It is ~390 KB and the live page fetches
  // the same file, so the second visit is cheap.
  try {
    state.letters = await loadMlp("/web/models/letters_mlp.json");
  } catch (error) {
    console.error("could not load the letters classifier", error);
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
    if (!state.letters) {
      setStatus(
        "The classifier did not load, so calibration cannot tell which letters the shipped " +
          "model misreads. You can still record and download holds.",
        { error: true },
      );
    }
  } catch (error) {
    console.error(error);
    setStatus(describeCameraError(error), { error: true });
  }
}

/* ------------------------------------------------------------------- events */

ui.stop.addEventListener("click", () => {
  state.stopRequested = true;
  setCue("Stopping…");
});

ui.undo.addEventListener("click", deleteLastHold);

ui.remove?.addEventListener("change", () => {
  if (ui.removeBtn) ui.removeBtn.disabled = state.running || !ui.remove.value;
});

ui.removeBtn?.addEventListener("click", () => {
  const letter = ui.remove.value;
  if (!letter) return;
  const total = counts().get(letter) ?? 0;
  if (!confirm(`Delete all ${total} holds for ${letter}?`)) return;
  state.samples = state.samples.filter((sample) => sample.label !== letter);
  persist();
  renderGrid();
  renderSummary();
  setStatus(`Deleted ${total} holds for ${letter}. Click ${letter} to record it again.`);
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
