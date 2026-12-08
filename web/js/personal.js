// A personal layer over the shipped letters model.
//
// The dataset model is trained on one stranger's hand. On a different signer the
// same handshape can land on the wrong side of a decision boundary at high
// confidence: measured on the first recording, this project's owner had N read
// as S in 5 of 5 samples at 0.80-0.94 confidence. Retraining on one person is
// not the fix. A small on-device layer that learns *this* hand is.
//
// The layer is tiny and readable on purpose:
//
//   * every calibration sample is standardised with pooled within-class
//     variance, shrunk towards the global variance so three samples per class
//     cannot produce a divide-by-tiny blowup;
//   * each calibrated letter becomes one centroid in that space;
//   * a frame is scored by squared distance to each centroid, plus an explicit
//     "other" score, so a hand matching none of the calibrated letters is
//     rejected instead of being forced into the nearest one.
//
// The base model is never modified. apply() only redistributes the probability
// mass that already sits on calibrated letters, so an uncalibrated letter can
// never lose mass to a calibrated one. When the layer rejects a frame the
// result is exactly the base model's own probabilities.
//
// The Python twin is scripts/personal.py. Change one, change the other and run
// scripts/test_personal_parity.py.

export const PERSONAL_VERSION = "personal-centroid-v1";

// A letter needs at least this many recorded holds before it may override. Two is
// enough for a centroid and a scale, and it is what the fastest calibration
// setting records; the variance is shrunk and floored so two holds cannot blow up.
export const MIN_SAMPLES = 2;

const DIM = 63;
const SHRINK = 0.5; // weight on within-class variance vs global variance
const FLOOR = 0.05; // floor for the per-dimension scale, in normalised units
const BETA = 1.0; // sharpness of the centroid logits
// "other" sits at sqrt(OTHER_K) times the typical within-class radius. Measured:
// the owner's own samples scored 2-24 against their own centroid, every dataset
// hand scored 120 or more.
const OTHER_K = 6.0;
const EPS = 1e-9;

const mean = (values) => (values.length ? values.reduce((a, b) => a + b, 0) / values.length : 0);

/**
 * Fit the personal layer.
 *
 * @param {Array<{label: string, vector: number[]}>} calibration
 * @returns {object|null} null when there is not enough data to say anything
 */
export function buildPersonalModel(calibration) {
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

  return {
    version: PERSONAL_VERSION,
    classes,
    mean: centre,
    scale,
    centroids: Object.fromEntries(centroids),
    expected: Math.max(mean(distances), EPS),
    counts: Object.fromEntries(classes.map((label) => [label, groups.get(label).length])),
  };
}

/** Likelihood over calibrated classes plus "other"; sums to 1. */
export function personalScores(model, vector) {
  const expected = Math.max(model.expected, EPS);
  const logits = {};

  for (const label of model.classes) {
    const centroid = model.centroids[label];
    let squared = 0;
    for (let d = 0; d < DIM; d += 1) {
      const value = (vector[d] - model.mean[d]) / model.scale[d];
      const delta = value - centroid[d];
      squared += delta * delta;
    }
    logits[label] = (-BETA * squared) / (2 * expected);
  }
  logits.other = -OTHER_K / 2;

  let top = -Infinity;
  for (const value of Object.values(logits)) top = Math.max(top, value);

  const weights = {};
  let total = 0;
  for (const [label, value] of Object.entries(logits)) {
    weights[label] = Math.exp(value - top);
    total += weights[label];
  }
  for (const label of Object.keys(weights)) weights[label] /= total;
  return weights;
}

/**
 * Blend the personal layer into the base model's probabilities.
 *
 * @param {string[]} classes model class order
 * @param {ArrayLike<number>} probabilities base softmax, same order
 * @returns {number[]} a distribution that sums to 1
 */
export function applyPersonal(classes, probabilities, model, vector) {
  const out = Array.from(probabilities, Number);
  const index = new Map(classes.map((label, i) => [label, i]));

  const personal = personalScores(model, vector);
  const calibrated = model.classes.filter((label) => index.has(label));
  let mass = 0;
  for (const label of calibrated) mass += out[index.get(label)];
  if (mass <= EPS) return out;

  const confidence = 1 - personal.other;
  if (confidence <= EPS) return out;

  let personalTotal = 0;
  for (const label of calibrated) personalTotal += personal[label];

  for (const label of calibrated) {
    const personalShare = personalTotal > EPS ? personal[label] / personalTotal : 0;
    const baseShare = out[index.get(label)] / mass;
    const share = confidence * personalShare + (1 - confidence) * baseShare;
    out[index.get(label)] = mass * share;
  }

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
