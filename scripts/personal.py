"""A personal correction layer over the shipped letters model.

The dataset model is trained on one stranger's hand. On a different signer the
same handshape can land on the wrong side of a decision boundary, always the same
way. Retraining on one person is not the fix; a small on-device layer that knows
*this* hand is. It is only as good as the signs it was recorded with: a wrong
shape teaches a wrong correction, so calibrate only with verified signs.

An earlier version of this layer re-weighted all calibrated letters with a
softmax plus an "other" hypothesis. It worked for three letters and broke for
twenty-four: with twenty-four near-tied hypotheses, one fixed "other" score is
always outvoted, so the layer overrode a base model that was 99.6% confident and
right, and it changed 197 of 1,219 predictions on the dataset signer. The
rejection signal is not a competing hypothesis, it is an absolute distance.

This layer is therefore a correction, not a classifier:

  * every calibration hold is standardised with pooled within-class variance,
    shrunk towards the global variance, so two or three holds per class cannot
    produce a divide-by-tiny blowup;
  * each calibrated letter becomes one centroid in that space;
  * the shipped model is run over the calibration holds, and where it reads a
    letter as the same wrong letter more often than not, that pair becomes a
    correction (``S -> M``, ``S -> N``, ``X -> D``, ...). The map comes only from
    calibration, so a letter the model already reads correctly is never touched;
  * a frame is corrected only if it sits within ``GATE`` times the typical
    within-class squared distance of the target centroid. That test does not
    care how many letters were calibrated, which is what went wrong before;
  * the correction moves ``alpha`` of the base's mass on the wrong letter onto
    the target and nothing else, so the result is still a distribution and every
    uncalibrated letter keeps its probability.

The first measurement used takes with incorrect handshapes and is retired to
eval/archive/. With correct signs, fitted on one take and scored on a separate
blind take: base 69.4% -> 73.6%, three holds fixed, none broken, and 0 of 1,219
predictions changed on the dataset signer.

The browser twin is web/js/personal.js. Change one, change the other and run
scripts/test_personal_parity.py.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Iterable, Sequence

# Bump when the maths changes. Stored calibration files carry it, so a stale
# model is detected instead of silently misreading every letter.
PERSONAL_VERSION = "personal-correction-v2"

# A letter needs this many holds before it may correct anything. Two is enough
# for a centroid and a scale, and it is what the fastest calibration setting
# records; the variance is shrunk and floored so two holds cannot blow up.
MIN_SAMPLES = 2

SHRINK = 0.5  # weight on within-class variance vs global variance
FLOOR = 0.05  # floor for the per-dimension scale, in normalised units
# A correction fires only when the frame is at most this many typical
# within-class squared distances from the target centroid: an absolute test that
# does not depend on how many letters were calibrated. 2.0 was the pre-registered
# default and is kept until a correct-sign take justifies changing it. The gate
# sets how far a frame may drift from the calibrated hand before the correction
# gives up; evaluate_personal.py prints a sweep so the trade is visible.
GATE = 2.0
EPS = 1e-9


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build(
    calibration: Iterable[tuple[str, Sequence[float]]],
    predict_base: Callable[[Sequence[float]], str] | None = None,
) -> dict | None:
    """Fit the personal layer.

    ``calibration`` is ``(label, vector63)`` pairs. ``predict_base`` returns the
    shipped model's top class for a vector; without it the layer has no
    correction map and therefore does nothing, which is the safe default.

    Returns ``None`` when there is not enough data to say anything useful.
    """
    groups: dict[str, list[list[float]]] = {}
    for label, vector in calibration:
        if vector is None or len(vector) != 63:
            continue
        groups.setdefault(label, []).append([float(value) for value in vector])

    classes = sorted(label for label, rows in groups.items() if len(rows) >= MIN_SAMPLES)
    if len(classes) < 2:
        return None

    rows = [row for label in classes for row in groups[label]]
    dim = 63

    mean = [_mean([row[d] for row in rows]) for d in range(dim)]

    class_means: dict[str, list[float]] = {}
    for label in classes:
        class_means[label] = [_mean([row[d] for row in groups[label]]) for d in range(dim)]

    within = []
    for d in range(dim):
        total = 0.0
        for label in classes:
            for row in groups[label]:
                delta = row[d] - class_means[label][d]
                total += delta * delta
        within.append(total / len(rows))
    overall = [
        _mean([(row[d] - mean[d]) ** 2 for row in rows]) for d in range(dim)
    ]

    scale = []
    for d in range(dim):
        variance = SHRINK * within[d] + (1.0 - SHRINK) * overall[d]
        scale.append(max(math.sqrt(max(variance, 0.0)), FLOOR))

    def standardise(vector: Sequence[float]) -> list[float]:
        return [(vector[d] - mean[d]) / scale[d] for d in range(dim)]

    centroids = {}
    for label in classes:
        standardised = [standardise(row) for row in groups[label]]
        centroids[label] = [_mean([row[d] for row in standardised]) for d in range(dim)]

    # Expected squared distance from a correct sample to its own centroid,
    # leave-one-out so a three-sample class does not measure itself against
    # itself and report an unrealistically tight fit.
    distances = []
    for label in classes:
        standardised = [standardise(row) for row in groups[label]]
        for index in range(len(standardised)):
            others = [row for i, row in enumerate(standardised) if i != index]
            centroid = [_mean([row[d] for row in others]) for d in range(dim)]
            limit = len(others) / max(len(others) - 1, 1)
            squared = sum((standardised[index][d] - centroid[d]) ** 2 for d in range(dim))
            distances.append(squared * limit)
    expected = max(_mean(distances), EPS)

    corrections = {}
    if predict_base is not None:
        # One measurement per hold, then a strict majority: two of three holds,
        # or both of two. A single unstable hold is not evidence, and the map is
        # the only thing that lets the layer change a base prediction.
        tally: dict[str, list[str]] = {}
        for label in classes:
            tops = [predict_base(row) for row in groups[label]]
            wrong = Counter(top for top in tops if top != label)
            if not wrong:
                continue
            key, count = wrong.most_common(1)[0]
            if count * 2 > len(tops):
                tally.setdefault(key, []).append(label)
        corrections = {key: sorted(targets) for key, targets in tally.items()}

    return {
        "version": PERSONAL_VERSION,
        "classes": classes,
        "mean": mean,
        "scale": scale,
        "centroids": {label: centroids[label] for label in classes},
        "expected": expected,
        "counts": {label: len(groups[label]) for label in classes},
        "corrections": corrections,
        "gate": GATE,
    }


def distances(model: dict, vector: Sequence[float]) -> dict[str, float]:
    """Squared standardised distance from ``vector`` to every calibrated centroid."""
    mean = model["mean"]
    scale = model["scale"]
    out = {}
    for label, centroid in model["centroids"].items():
        squared = 0.0
        for d in range(63):
            value = (vector[d] - mean[d]) / scale[d]
            delta = value - centroid[d]
            squared += delta * delta
        out[label] = squared
    return out


def apply(
    classes: Sequence[str],
    probabilities: Sequence[float],
    model: dict,
    vector: Sequence[float],
) -> list[float]:
    """Correct the base model's reading of one frame.

    Returns the base distribution unchanged unless all three hold:

    * the base's top class is a correction key measured during calibration;
    * the target centroid is within ``GATE`` typical distances of the frame;
    * the frame is closer to the target than to the base's own class centroid.

    When it does fire, ``alpha`` of the mass on the wrong letter moves to the
    target. Nothing else changes, so an uncalibrated letter keeps its
    probability and a frame that matches nothing keeps the base model exactly.
    """
    out = [float(value) for value in probabilities]
    index = {label: i for i, label in enumerate(classes)}

    corrections = model.get("corrections") or {}
    if not corrections:
        return out

    base_index = max(range(len(out)), key=out.__getitem__)
    targets = corrections.get(classes[base_index])
    if not targets:
        return out

    # One distance pass, then the nearest of the mapped targets. When the base
    # misreads two letters the same way (S for both M and N), geometry decides.
    measured = distances(model, vector)
    target = min((label for label in targets if label in measured), key=measured.__getitem__, default=None)
    if target is None or target not in index:
        return out

    threshold = max(model.get("gate", GATE), 0.0) * max(model["expected"], EPS)
    if measured[target] > threshold:
        return out

    base_distance = measured.get(classes[base_index])
    if base_distance is None:
        alpha = 1.0
    else:
        alpha = min(1.0, max(0.0, (base_distance - measured[target]) / threshold))
    if alpha <= 0.0:
        return out

    out[index[target]] += alpha * out[base_index]
    out[base_index] *= 1.0 - alpha
    return out


def read_samples(payloads: Iterable[dict]) -> list[dict]:
    """Flatten recorded sample files into one row per hold.

    A hold is one short recording of a sign. Averaging its frames before fitting
    keeps a long hold from counting ten times as much as a short one, which
    matters when two letters have very different recording lengths.
    """
    rows = []
    for payload in payloads:
        name = payload.get("_file", "?")
        for sample in payload.get("samples", []):
            if sample.get("kind") not in (None, "letter"):
                continue
            frames = [frame for frame in sample.get("frames", []) if frame and len(frame) == 63]
            if not frames:
                continue
            vector = [sum(frame[d] for frame in frames) / len(frames) for d in range(63)]
            rows.append({"label": sample["label"], "file": name, "vector": vector})
    return rows
