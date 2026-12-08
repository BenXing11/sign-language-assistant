/**
 * Landmark normalisation - the contract between the browser, the training
 * scripts and the model.
 *
 * Training data and live input must go through exactly the same maths, so this
 * file has a Python twin (scripts/normalize.py). If you change one, change the
 * other and bump NORMALIZER in app/config.py. Samples store the version they
 * were captured with so mixed data is detectable.
 *
 * What it does, and why:
 *   translate  - subtract the wrist (landmark 0), so position on screen vanishes
 *   scale      - divide by wrist-to-middle-finger-MCP distance, so camera
 *                distance and hand size vanish
 *   no rotation - deliberate. G/Q and H/U differ only by orientation, so
 *                de-rotating would delete the signal we need. Rotation
 *                robustness comes from augmentation during training instead.
 *
 * Output: 63 numbers, 21 landmarks x (x, y, z).
 */

export const NORMALIZER = "wrist-scale-v1";
export const LANDMARK_COUNT = 21;
export const FEATURE_COUNT = LANDMARK_COUNT * 3;

const WRIST = 0;
const MIDDLE_FINGER_MCP = 9;

const round5 = (value) => Math.round(value * 1e5) / 1e5;

function distance(a, b) {
  // sqrt of the sum of squares rather than Math.hypot: hypot implementations
  // differ in the last bits between JS engines and Python, and the parity test
  // between this file and scripts/normalize.py must be exact.
  const dx = a.x - b.x;
  const dy = a.y - b.y;
  const dz = a.z - b.z;
  return Math.sqrt(dx * dx + dy * dy + dz * dz);
}

/**
 * @param {Array<{x:number,y:number,z:number}>} landmarks 21 points, image-normalised
 * @returns {number[]|null} 63 floats, or null when the input is unusable
 */
export function normalizeLandmarks(landmarks) {
  if (!Array.isArray(landmarks) || landmarks.length !== LANDMARK_COUNT) return null;

  const wrist = landmarks[WRIST];
  const scale = distance(wrist, landmarks[MIDDLE_FINGER_MCP]);
  if (!Number.isFinite(scale) || scale < 1e-6) return null;

  const out = new Array(FEATURE_COUNT);
  for (let i = 0; i < LANDMARK_COUNT; i += 1) {
    const point = landmarks[i];
    const base = i * 3;
    out[base] = round5((point.x - wrist.x) / scale);
    out[base + 1] = round5((point.y - wrist.y) / scale);
    out[base + 2] = round5((point.z - wrist.z) / scale);
  }
  return out;
}
