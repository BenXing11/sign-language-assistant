"""A personal layer over the shipped letters model.

The dataset model is trained on one stranger's hand. On a different signer the
same handshape can land on the wrong side of a decision boundary at high
confidence - measured here, the project owner's N was read as S in 5 of 5
samples at 0.80-0.94 confidence. Retraining on one person is not the fix; a
small on-device layer that learns *this* hand is.

The layer is deliberately tiny and readable:

  * every calibration sample is standardised with pooled within-class variance,
    shrunk towards the global variance so three samples per class cannot produce
    a divide-by-tiny blowup;
  * each calibrated letter becomes one centroid in that space;
  * a frame is scored by its squared distance to each centroid, plus an explicit
    "other" score, so a hand that matches none of the calibrated letters can
    still be rejected instead of being forced into the nearest one.

The model itself is never touched. :func:`apply` redistributes only the base
probability mass that already landed on calibrated letters, so a letter the
user did not calibrate cannot gain mass out of nowhere.

The browser twin is web/js/personal.js. Change one, change the other and run
scripts/test_personal_parity.py.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

# Bump when the maths changes. Stored calibration files carry it, so a stale
# model is detected instead of silently misreading every letter.
PERSONAL_VERSION = "personal-centroid-v1"

# A letter needs this many holds before it may override the base model. Two is
# enough for a centroid and a scale, and it is what the fastest calibration
# setting records; the variance is shrunk and floored so two holds cannot blow up.
MIN_SAMPLES = 2

SHRINK = 0.5  # weight on within-class variance vs global variance
FLOOR = 0.05  # floor for the per-dimension scale, in normalised units
BETA = 1.0  # sharpness of the centroid logits
# The "other" hypothesis sits at sqrt(OTHER_K) times the typical within-class
# radius. Measured on the first recording: the owner's own samples scored 2-24
# (squared, standardised) against their own centroid while every dataset hand
# scored 120 or more, so 6 keeps calibration honest without rejecting the user.
OTHER_K = 6.0
EPS = 1e-9


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build(calibration: Iterable[tuple[str, Sequence[float]]]) -> dict | None:
    """Fit the personal layer.

    ``calibration`` is ``(label, vector63)`` pairs. Returns ``None`` when there
    is not enough data to say anything useful.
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

    return {
        "version": PERSONAL_VERSION,
        "classes": classes,
        "mean": mean,
        "scale": scale,
        "centroids": {label: centroids[label] for label in classes},
        "expected": expected,
        "counts": {label: len(groups[label]) for label in classes},
    }


def scores(model: dict, vector: Sequence[float]) -> dict[str, float]:
    """Likelihood over calibrated classes plus ``"other"`` (sums to 1)."""
    mean = model["mean"]
    scale = model["scale"]
    expected = max(model["expected"], EPS)

    logits: dict[str, float] = {}
    for label in model["classes"]:
        centroid = model["centroids"][label]
        squared = 0.0
        for d in range(63):
            value = (vector[d] - mean[d]) / scale[d]
            delta = value - centroid[d]
            squared += delta * delta
        logits[label] = -BETA * squared / (2.0 * expected)
    logits["other"] = -OTHER_K / 2.0

    top = max(logits.values())
    weights = {label: math.exp(value - top) for label, value in logits.items()}
    total = sum(weights.values())
    return {label: value / total for label, value in weights.items()}


def apply(
    classes: Sequence[str],
    probabilities: Sequence[float],
    model: dict,
    vector: Sequence[float],
) -> list[float]:
    """Blend the personal layer into the base model's probabilities.

    Only the mass already sitting on calibrated classes is redistributed, and
    only as far as the personal layer is willing to commit. Two consequences,
    both deliberate:

    * an uncalibrated letter can never lose mass to a calibrated one, so the
      layer cannot invent a letter the base model never considered;
    * when the personal layer rejects a frame (``other`` near 1), the blend
      collapses back to the base model exactly. Measured on dataset hands, which
      belong to a different signer, that is what happens for every frame.
    """
    out = [float(value) for value in probabilities]
    index = {label: i for i, label in enumerate(classes)}

    personal = scores(model, vector)
    calibrated = [label for label in model["classes"] if label in index]
    mass = sum(out[index[label]] for label in calibrated)
    if mass <= EPS:
        return out

    confidence = 1.0 - personal["other"]
    if confidence <= EPS:
        return out

    # Personal share inside the calibrated set, and the base's own share, mixed
    # by how sure the personal layer is that this frame belongs to any of them.
    personal_total = sum(personal[label] for label in calibrated)
    base_total = mass
    for label in calibrated:
        personal_share = personal[label] / personal_total if personal_total > EPS else 0.0
        base_share = out[index[label]] / base_total
        share = confidence * personal_share + (1.0 - confidence) * base_share
        out[index[label]] = mass * share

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
