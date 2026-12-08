// Camera + MediaPipe Hand Landmarker plumbing shared by both pages.

import {
  HAND_MODEL_PATH,
  LANDMARKER_INFO,
  TASKS_VISION_BASE,
  loadTasksVision,
} from "./vendor.js";

export { LANDMARKER_INFO };

/** Builds the detector. Tries the GPU delegate, falls back to CPU. */
export async function createLandmarker({ numHands = 1 } = {}) {
  const { FilesetResolver, HandLandmarker } = await loadTasksVision();
  const fileset = await FilesetResolver.forVisionTasks(`${TASKS_VISION_BASE}/wasm`);

  const options = (delegate) => ({
    baseOptions: { modelAssetPath: HAND_MODEL_PATH, delegate },
    runningMode: "VIDEO",
    numHands,
    minHandDetectionConfidence: 0.5,
    minHandPresenceConfidence: 0.5,
    minTrackingConfidence: 0.5,
  });

  try {
    return await HandLandmarker.createFromOptions(fileset, options("GPU"));
  } catch (error) {
    console.warn("GPU delegate unavailable, retrying on CPU:", error.message);
    return HandLandmarker.createFromOptions(fileset, options("CPU"));
  }
}

/**
 * Opens the webcam and attaches it to the <video>.
 * @returns {Promise<{stream: MediaStream, width: number, height: number}>}
 */
export async function openCamera(video, { width = 960, height = 720 } = {}) {
  if (!navigator.mediaDevices?.getUserMedia) {
    throw new Error(
      "This browser has no camera API. Use Chrome, Edge or Firefox, opened on https:// or localhost.",
    );
  }

  const stream = await navigator.mediaDevices.getUserMedia({
    audio: false,
    video: {
      width: { ideal: width },
      height: { ideal: height },
      frameRate: { ideal: 30 },
      facingMode: "user",
    },
  });

  video.srcObject = stream;
  video.muted = true;
  video.playsInline = true;
  await video.play();

  if (!video.videoWidth) {
    await new Promise((resolve) => {
      video.addEventListener("loadedmetadata", resolve, { once: true });
    });
  }

  return { stream, width: video.videoWidth, height: video.videoHeight };
}

export function stopStream(stream) {
  stream?.getTracks().forEach((track) => track.stop());
}

/**
 * Runs detection on a requestAnimationFrame loop, capped to `targetFps`.
 * Keeps the newest result in `loop.latest` so capture code can read it without
 * duplicating the loop.
 */
export function startLoop({ video, landmarker, onResult, targetFps = 30 }) {
  const interval = 1000 / targetFps;
  let rafId = 0;
  let lastVideoTime = -1;
  let lastRun = 0;
  let stopped = false;

  const state = { latest: null, results: 0 };

  function tick() {
    if (stopped) return;
    rafId = requestAnimationFrame(tick);

    const now = performance.now();
    if (now - lastRun < interval) return;
    if (video.readyState < 2 || !video.videoWidth) return;
    if (video.currentTime === lastVideoTime) return;

    lastVideoTime = video.currentTime;
    lastRun = now;

    // Timestamps must increase; performance.now() does.
    const result = landmarker.detectForVideo(video, now);
    state.results += 1;
    state.latest = { result, at: now };
    onResult?.(result, now);
  }

  rafId = requestAnimationFrame(tick);

  return {
    state,
    stop() {
      stopped = true;
      cancelAnimationFrame(rafId);
    },
  };
}

/** Turns a thrown DOMException into something a person can act on. */
export function describeCameraError(error) {
  const name = error?.name ?? "";
  if (name === "NotAllowedError" || name === "SecurityError") {
    return "Camera permission was denied. Allow camera access in the address bar, then reload.";
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return "No camera found. Plug one in, then reload.";
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return "The camera is busy in another app. Close it (Teams, Zoom, OBS...), then reload.";
  }
  if (name === "OverconstrainedError") {
    return "This camera cannot do the requested resolution. Try a different browser.";
  }
  return error?.message || "Could not start the camera.";
}
