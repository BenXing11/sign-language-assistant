"""Python twin of web/js/normalize.js.

Training data and live browser input must go through identical maths, or the
model is evaluated on a function the app never calls. scripts/test_normalize_parity.py
runs both implementations on the same vectors and fails on any difference.

Keep the operations in the same order as the JS, and round the same way:
JavaScript's Math.round rounds half towards +infinity, Python's round() rounds
half to even, so round() is not a substitute.
"""

from __future__ import annotations

import math
from typing import Sequence

NORMALIZER = "wrist-scale-v1"
LANDMARK_COUNT = 21
FEATURE_COUNT = LANDMARK_COUNT * 3

WRIST = 0
MIDDLE_FINGER_MCP = 9


def _round5(value: float) -> float:
    """Matches JavaScript's Math.round(value * 1e5) / 1e5."""
    return math.floor(value * 1e5 + 0.5) / 1e5


def _distance(a: Sequence[float], b: Sequence[float]) -> float:
    dx = a[0] - b[0]
    dy = a[1] - b[1]
    dz = a[2] - b[2]
    return math.sqrt(dx * dx + dy * dy + dz * dz)


def normalize_landmarks(points: Sequence[Sequence[float]]) -> list[float] | None:
    """Translate to the wrist, scale by hand size, keep orientation.

    `points` is 21 x (x, y, z) in image-normalised coordinates. Returns 63
    floats, or None when the input cannot be normalised (wrong length, or a
    degenerate hand where the wrist sits on top of the middle finger base).
    """
    if len(points) != LANDMARK_COUNT:
        return None

    wrist = points[WRIST]
    scale = _distance(wrist, points[MIDDLE_FINGER_MCP])
    if not math.isfinite(scale) or scale < 1e-6:
        return None

    out: list[float] = []
    for point in points:
        out.append(_round5((point[0] - wrist[0]) / scale))
        out.append(_round5((point[1] - wrist[1]) / scale))
        out.append(_round5((point[2] - wrist[2]) / scale))
    return out
