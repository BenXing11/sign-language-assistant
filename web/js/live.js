import { createLandmarker, openCamera, startLoop, describeCameraError } from "./hands.js";
import { createOverlay } from "./draw.js";

const $ = (id) => document.getElementById(id);

const video = $("video");
const overlay = createOverlay($("overlay"), video);
const statusEl = $("stage-status");

const stats = {
  fps: $("stat-fps"),
  hand: $("stat-hand"),
  side: $("stat-side"),
  score: $("stat-score"),
};
const footprintEl = $("stat-footprint");

let framesThisSecond = 0;
let secondStartedAt = performance.now();

function setStatus(message, { error = false } = {}) {
  statusEl.textContent = message;
  statusEl.hidden = !message;
  statusEl.dataset.tone = error ? "error" : "info";
}

function resetStats() {
  stats.fps.textContent = "—";
  stats.hand.textContent = "none";
  stats.side.textContent = "—";
  stats.score.textContent = "—";
}

async function boot() {
  resetStats();

  try {
    const config = await fetch("/api/config").then((r) => r.json());
    if (footprintEl) {
      footprintEl.textContent = `${config.landmarker.landmarks_per_hand} points · ${config.normalizer}`;
    }
  } catch {
    /* the config line is decoration; the camera still works without it */
  }

  try {
    setStatus("Loading the hand model (~8 MB, cached after the first load)…");
    const landmarker = await createLandmarker();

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
        overlay.draw(hands);

        const category = result.handedness?.[0]?.[0];
        stats.hand.textContent = hands.length ? `${hands.length}` : "none";
        stats.side.textContent = category?.categoryName ?? "—";
        stats.score.textContent = category ? category.score.toFixed(2) : "—";

        framesThisSecond += 1;
        const now = performance.now();
        if (now - secondStartedAt >= 1000) {
          stats.fps.textContent = Math.round((framesThisSecond * 1000) / (now - secondStartedAt));
          framesThisSecond = 0;
          secondStartedAt = now;
        }
      },
    });
  } catch (error) {
    console.error(error);
    setStatus(describeCameraError(error), { error: true });
  }
}

boot();
