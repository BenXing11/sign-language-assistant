// The hearing person's half: speech in, signing cues out.
//
// Recording is an explicit start/stop rather than push-to-talk, because holding
// a button down while talking is awkward with a mouse and impossible with a
// screen reader. The limit is short so a file never grows large.

const $ = (id) => document.getElementById(id);

const MAX_MS = 45_000;

const button = $("btn-talk");
const buttonLabel = $("talk-label");
const statusEl = $("talk-status");
const heardEl = $("heard");
const summaryEl = $("summary");
const listEl = $("cue-list");
const emptyEl = $("cue-empty");

const state = {
  recorder: null,
  chunks: [],
  stream: null,
  startedAt: 0,
  ticker: 0,
  autoStop: 0,
  busy: false,
};

function setStatus(message, { error = false } = {}) {
  statusEl.textContent = message;
  statusEl.dataset.tone = error ? "error" : "info";
}

function setBusy(busy) {
  state.busy = busy;
  button.disabled = busy;
  button.dataset.busy = busy ? "true" : "false";
}

/* --------------------------------------------------------------- recording */

function preferredType() {
  const options = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/mp4",
    "audio/ogg;codecs=opus",
  ];
  return options.find((type) => MediaRecorder.isTypeSupported(type)) ?? "";
}

async function startRecording() {
  if (state.busy || state.recorder) return;

  try {
    state.stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, channelCount: 1 },
    });
  } catch (error) {
    setStatus(describeMicrophoneError(error), { error: true });
    return;
  }

  state.chunks = [];
  const type = preferredType();
  const recorder = new MediaRecorder(state.stream, type ? { mimeType: type } : undefined);
  state.recorder = recorder;
  state.startedAt = performance.now();

  recorder.addEventListener("dataavailable", (event) => {
    if (event.data.size) state.chunks.push(event.data);
  });
  recorder.addEventListener("stop", () => {
    const blob = new Blob(state.chunks, { type: recorder.mimeType || "audio/webm" });
    cleanupRecording();
    if (blob.size < 1200) {
      setStatus("That was too short to hear. Hold the button a little longer and talk normally.", {
        error: true,
      });
      return;
    }
    transcribe(blob);
  });

  recorder.start();
  button.dataset.recording = "true";
  buttonLabel.textContent = "Stop and translate";

  state.ticker = setInterval(() => {
    const seconds = ((performance.now() - state.startedAt) / 1000).toFixed(1);
    setStatus(`Recording ${seconds}s. Press again to stop.`);
  }, 200);

  state.autoStop = setTimeout(stopRecording, MAX_MS);
}

function stopRecording() {
  if (!state.recorder) return;
  state.recorder.stop();
}

function cleanupRecording() {
  clearInterval(state.ticker);
  clearTimeout(state.autoStop);
  state.stream?.getTracks().forEach((track) => track.stop());
  state.stream = null;
  state.recorder = null;
  button.dataset.recording = "false";
  buttonLabel.textContent = "Start speaking";
}

async function transcribe(blob) {
  setBusy(true);
  setStatus("Transcribing with Whisper…");

  const form = new FormData();
  const extension = blob.type.includes("mp4") ? "mp4" : blob.type.includes("ogg") ? "ogg" : "webm";
  form.append("audio", blob, `speech.${extension}`);

  try {
    const response = await fetch("/api/transcribe", { method: "POST", body: form });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      setStatus(body.detail ?? `Transcription failed (HTTP ${response.status}).`, { error: true });
      return;
    }
    if (!body.text) {
      setStatus("Whisper heard nothing in that recording. Try again a little closer to the mic.", {
        error: true,
      });
      return;
    }
    setStatus(`Transcribed with ${body.model}.`);
    showSentence(body.text);
    await requestCues(body.text);
  } catch (error) {
    console.error(error);
    setStatus("Could not reach the server. Is the app running?", { error: true });
  } finally {
    setBusy(false);
  }
}

/* -------------------------------------------------------------------- cues */

async function requestCues(text) {
  try {
    const response = await fetch("/api/cues", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text }),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      setStatus(body.detail ?? `Could not build cues (HTTP ${response.status}).`, { error: true });
      return;
    }
    renderCues(body);
  } catch (error) {
    console.error(error);
    setStatus("Could not reach the server for the cues.", { error: true });
  }
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

const TAG_TEXT = {
  sign: "word sign",
  fingerspell: "fingerspell",
  unsupported: "cannot show",
};

function showSentence(text) {
  heardEl.textContent = text;
  emptyEl.hidden = true;
}

function cueRow(cue) {
  const row = element("li", `cue-row cue-row--${cue.kind}`);
  row.append(element("span", "cue-tag", TAG_TEXT[cue.kind] ?? cue.kind));
  row.append(element("b", "cue-row__word", cue.word));

  if (cue.kind === "sign") {
    row.append(element("span", "cue-row__detail", `Sign “${cue.label}”.`));
    return row;
  }

  if (cue.kind === "fingerspell") {
    const chips = element("span", "chips");
    for (const letter of cue.letters) chips.append(element("span", "chip", letter));
    for (const letter of cue.unsupported) {
      const chip = element("span", "chip chip--unsupported", letter);
      chip.title = `${letter} needs motion and is not recognised`;
      chips.append(chip);
    }
    row.append(chips);
    if (cue.unsupported.length) {
      const which = cue.unsupported.join(" and ");
      row.append(
        element(
          "span",
          "cue-row__detail cue-row__detail--warn",
          `${which} ${cue.unsupported.length === 1 ? "is" : "are"} not recognised: ` +
            "the classifier reads a single hand shape, not motion.",
        ),
      );
    }
    return row;
  }

  row.append(element("span", "cue-row__detail cue-row__detail--warn", "No letters to fingerspell."));
  return row;
}

function renderCues(result) {
  showSentence(result.text);

  const summary = result.summary ?? {};
  summaryEl.hidden = false;
  summaryEl.replaceChildren(
    element("span", "summary__item", `${summary.signs ?? 0} word sign${summary.signs === 1 ? "" : "s"}`),
    element(
      "span",
      "summary__item",
      `${summary.fingerspelled ?? 0} fingerspelled word${summary.fingerspelled === 1 ? "" : "s"}`,
    ),
    ...(summary.unsupported
      ? [element("span", "summary__item summary__item--warn", `${summary.unsupported} cannot be shown`)]
      : []),
  );

  listEl.replaceChildren(...(result.cues ?? []).map(cueRow));
}

/* -------------------------------------------------------------------- boot */

function describeMicrophoneError(error) {
  const name = error?.name ?? "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Microphone permission was denied. Allow it in the address bar, then try again.";
  }
  if (name === "NotFoundError") return "No microphone found. Plug one in, then try again.";
  if (name === "NotReadableError") {
    return "The microphone is busy in another app. Close it (Teams, Zoom...), then try again.";
  }
  return error?.message || "Could not start the microphone.";
}

button.addEventListener("click", () => {
  if (state.recorder) stopRecording();
  else startRecording();
});

$("type-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = $("type-input").value.trim();
  if (!text) return;
  setStatus("Building cues from what you typed.");
  showSentence(text);
  await requestCues(text);
});

/* ------------------------------------------------------------ model status */

async function loadWordSignStatus() {
  const note = $("words-note");
  try {
    const data = await fetch("/api/eval").then((response) => response.json());
    if (data.words) return; // the word model is shipped; no note needed
    const reason =
      data.words_status?.reason ?? "Word-sign recognition is not available in this build.";
    note.textContent = `Word-sign cards are unavailable in this build, so every reply is fingerspelled. ${reason}`;
    note.hidden = false;
  } catch (error) {
    // A missing status note is not worth an error banner.
    console.warn("word-sign status unavailable", error);
  }
}

loadWordSignStatus();
