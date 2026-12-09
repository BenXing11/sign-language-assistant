// A personal correction layer over the shipped letters model.
//
// The dataset model is trained on one stranger's hand. On a different signer the
// same handshape can land on the wrong side of a decision boundary, always the
// same way. Retraining on one person is not the fix. A small on-device layer that
// knows *this* hand is, but only if the calibration signs are correct: a wrong
// shape teaches the wrong correction. The first take recorded for this project
// used incorrect handshapes, so its measured result is retired to
// eval/archive/ and is not evidence about the layer.
//
// An earlier version re-weighted all calibrated letters with a softmax plus an
// "other" hypothesis. It worked for three letters and broke for twenty-four:
// with twenty-four near-tied hypotheses one fixed "other" score is always
// outvoted, so the layer overrode a base model that was right and confident, and
// it changed 197 of 1,219 predictions on the dataset signer. The rejection
// signal is an absolute distance, not a competing hypothesis.
//
// This layer is a correction, not a classifier:
//
//   * every calibration hold is standardised with pooled within-class variance,
//     shrunk towards the global variance, so two or three holds per class cannot
//     produce a divide-by-tiny blowup;
//   * each calibrated letter becomes one centroid in that space;
//   * the shipped model is run over the calibration holds, and where it reads a
//     letter as the same wrong letter more often than not, that pair becomes a
//     correction (S -> M, S -> N, X -> D, ...). The map comes only from
//     calibration, so a letter the model already reads correctly is never
//     touched;
//   * a frame is corrected only if it sits within GATE times the typical
//     within-class squared distance of the target centroid. That test does not
//     care how many letters were calibrated, which is what went wrong before;
//   * the correction moves alpha of the base's mass on the wrong letter onto the
//     target and nothing else.
//
// The old measurement used incorrect handshapes and is archived. With correct
// signs, fitted on one take and scored on a separate blind take: 69.4% -> 73.6%,
// three holds fixed, none broken, and 0 of 1,219 predictions changed on the
// dataset signer.
//
// The Python twin is scripts/personal.py. Change one, change the other and run
// scripts/test_personal_parity.py.

export const PERSONAL_VERSION = "personal-correction-v2";

// A letter needs at least this many recorded holds before it may correct. Two is
// enough for a centroid and a scale, and it is what the fastest calibration
// setting records; the variance is shrunk and floored so two holds cannot blow up.
export const MIN_SAMPLES = 2;

// A correction fires only when the frame is at most this many typical
// within-class squared distances from the target centroid. Measured on the
// owner's two sessions: the holds the layer fixes score 0.25-1.49, and the
// nearest frame from a different signer that the base model reads as a
// correction key scores 2.24. The safe band is 1.5-2.2; 2.0 is the value fixed
// before the blind session was scored. 2.25 changes one other-signer prediction.
export const GATE = 2.0;

const DIM = 63;
const SHRINK = 0.5; // weight on within-class variance vs global variance
const FLOOR = 0.05; // floor for the per-dimension scale, in normalised units
const EPS = 1e-9;

const mean = (values) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0);

/**
 * Fit the personal layer.
 *
 * @param {Array<{label: string, vector: number[]}>} calibration
 * @param {(vector: number[]) => string} [predictBase] shipped model's top class
 * @returns {object|null} null when there is not enough data to say anything
 */
export function buildPersonalModel(calibration, predictBase = null) {
  const groups = new Map();
  for (const row of calibration) {
    const vector = row?.vector;
    if (!Array.isArray(vector) || vector.length !== DIM) continue;
    if (!groups.has(row.label)) groups.set(row.label, []);
    groups.get(row.label).push(vector.map(Number));
  }

  const classes = [...groups.keys()]
    .filter((label) => groups.get(label).length >= MIN_SAMPLES)
    .sort();
  if (classes.length < 2) return null;

  const rows = classes.flatMap((label) => groups.get(label));

  const centre = new Array(DIM);
  for (let d = 0; d < DIM; d += 1) centre[d] = mean(rows.map((row) => row[d]));

  const classMeans = new Map();
  for (const label of classes) {
    const members = groups.get(label);
    const values = new Array(DIM);
    for (let d = 0; d < DIM; d += 1) values[d] = mean(members.map((row) => row[d]));
    classMeans.set(label, values);
  }

  const scale = new Array(DIM);
  for (let d = 0; d < DIM; d += 1) {
    let within = 0;
    for (const label of classes) {
      const centreOfClass = classMeans.get(label)[d];
      for (const row of groups.get(label)) within += (row[d] - centreOfClass) ** 2;
    }
    within /= rows.length;
    let overall = 0;
    for (const row of rows) overall += (row[d] - centre[d]) ** 2;
    overall /= rows.length;
    const variance = SHRINK * within + (1 - SHRINK) * overall;
    scale[d] = Math.max(Math.sqrt(Math.max(variance, 0)), FLOOR);
  }

  const standardise = (vector) => {
    const out = new Array(DIM);
    for (let d = 0; d < DIM; d += 1) out[d] = (vector[d] - centre[d]) / scale[d];
    return out;
  };

  const centroids = new Map();
  for (const label of classes) {
    const members = groups.get(label).map(standardise);
    const values = new Array(DIM);
    for (let d = 0; d < DIM; d += 1) values[d] = mean(members.map((row) => row[d]));
    centroids.set(label, values);
  }

  // Expected squared distance from a correct sample to its own centroid,
  // leave-one-out so a three-sample class cannot measure itself against itself
  // and report an unrealistically tight fit.
  const distances = [];
  for (const label of classes) {
    const members = groups.get(label).map(standardise);
    for (let index = 0; index < members.length; index += 1) {
      const others = members.filter((_, i) => i !== index);
      const centroid = new Array(DIM);
      for (let d = 0; d < DIM; d += 1) centroid[d] = mean(others.map((row) => row[d]));
      const limit = others.length / Math.max(others.length - 1, 1);
      let squared = 0;
      for (let d = 0; d < DIM; d += 1) squared += (members[index][d] - centroid[d]) ** 2;
      distances.push(squared * limit);
    }
  }

  // One measurement per hold, then a strict majority: two of three holds, or
  // both of two. A single unstable hold is not evidence, and this map is the
  // only thing that lets the layer change a base prediction.
  const corrections = {};
  if (typeof predictBase === "function") {
    for (const label of classes) {
      const tops = groups.get(label).map((row) => predictBase(row));
      const counts = new Map();
      for (const top of tops) {
        if (top === label) continue;
        counts.set(top, (counts.get(top) ?? 0) + 1);
      }
      let key = null;
      let count = 0;
      for (const [candidate, tally] of counts) {
        if (tally > count) {
          key = candidate;
          count = tally;
        }
      }
      if (key !== null && count * 2 > tops.length) {
        if (!corrections[key]) corrections[key] = [];
        corrections[key].push(label);
      }
    }
    for (const key of Object.keys(corrections)) corrections[key].sort();
  }

  return {
    version: PERSONAL_VERSION,
    classes,
    mean: centre,
    scale,
    centroids: Object.fromEntries(centroids),
    expected: Math.max(mean(distances), EPS),
    counts: Object.fromEntries(classes.map((label) => [label, groups.get(label).length])),
    corrections,
    gate: GATE,
  };
}

/** Squared standardised distance from a frame to every calibrated centroid. */
export function personalDistances(model, vector) {
  const out = {};
  for (const label of model.classes) {
    const centroid = model.centroids[label];
    let squared = 0;
    for (let d = 0; d < DIM; d += 1) {
      const value = (vector[d] - model.mean[d]) / model.scale[d];
      const delta = value - centroid[d];
      squared += delta * delta;
    }
    out[label] = squared;
  }
  return out;
}

/**
 * Correct the base model's reading of one frame.
 *
 * @param {string[]} classes model class order
 * @param {ArrayLike<number>} probabilities base softmax, same order
 * @returns {number[]} a distribution that sums to 1
 */
export function applyPersonal(classes, probabilities, model, vector) {
  const out = Array.from(probabilities, Number);
  const index = new Map(classes.map((label, i) => [label, i]));

  const corrections = model.corrections ?? {};
  if (!Object.keys(corrections).length) return out;

  let baseIndex = 0;
  for (let i = 1; i < out.length; i += 1) if (out[i] > out[baseIndex]) baseIndex = i;
  const targets = corrections[classes[baseIndex]];
  if (!targets || !targets.length) return out;

  // One distance pass, then the nearest mapped target. When the base misreads
  // two letters the same way (S for both M and N), geometry decides.
  const measured = personalDistances(model, vector);
  let target = null;
  for (const label of targets) {
    if (!(label in measured)) continue;
    if (target === null || measured[label] < measured[target]) target = label;
  }
  if (target === null || !index.has(target)) return out;

  const threshold = (model.gate ?? GATE) * Math.max(model.expected, EPS);
  if (measured[target] > threshold) return out;

  const baseDistance = measured[classes[baseIndex]];
  const alpha =
    baseDistance === undefined
      ? 1
      : Math.min(1, Math.max(0, (baseDistance - measured[target]) / threshold));
  if (alpha <= 0) return out;

  out[index.get(target)] += alpha * out[baseIndex];
  out[baseIndex] *= 1 - alpha;
  return out;
}

/** Convenience: the top class plus its probability, for a plain array. */
export function bestOf(classes, probabilities) {
  let index = 0;
  for (let i = 1; i < probabilities.length; i += 1) {
    if (probabilities[i] > probabilities[index]) index = i;
  }
  return { label: classes[index], probability: probabilities[index], index };
}

/**
 * Flatten recorded sample files into ``{label, vector}`` rows, one row per hold.
 *
 * A hold is one short recording of a sign. Averaging its frames before fitting
 * keeps a long hold from counting ten times as much as a short one, which
 * matters when two letters have very different recording lengths.
 */
export function calibrationRows(payloads) {
  const rows = [];
  for (const payload of payloads) {
    for (const sample of payload?.samples ?? []) {
      if (sample.kind && sample.kind !== "letter") continue;
      const frames = (sample.frames ?? []).filter((frame) => Array.isArray(frame) && frame.length === DIM);
      if (!frames.length) continue;
      const vector = new Array(DIM);
      for (let d = 0; d < DIM; d += 1) {
        let total = 0;
        for (const frame of frames) total += frame[d];
        vector[d] = total / frames.length;
      }
      rows.push({ label: sample.label, vector });
    }
  }
  return rows;
}
