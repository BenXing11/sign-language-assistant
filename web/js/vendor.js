// Where MediaPipe comes from. Default: Google's CDN, so the repo stays small.
//
// Offline / flaky-wifi fallback: run `python scripts/fetch_vendor.py`. That
// copies the wasm runtime and the hand model into web/vendor/ and rewrites only
// the two marked blocks below, so `git diff` shows exactly what changed.
// `python scripts/fetch_vendor.py --restore` puts the CDN URLs back.

// <vendor:base>
export const TASKS_VISION_BASE = "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.3.0";
// </vendor:base>

// <vendor:model>
export const HAND_MODEL_PATH = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task";
// </vendor:model>

/** Loaded lazily so a CDN hiccup reads as a normal error, not a blank page. */
export async function loadTasksVision() {
  return import(`${TASKS_VISION_BASE}/vision_bundle.mjs`);
}

export const LANDMARKER_INFO = {
  package: "@mediapipe/tasks-vision",
  version: "1.3.0",
  model: "hand_landmarker.task (float16)",
};
