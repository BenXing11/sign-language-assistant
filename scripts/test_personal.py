"""Unit checks for the personal layer.

    python scripts/test_personal.py

These use synthetic hands, so they prove the maths and the safety rules, not
that calibration helps a real person. That is scripts/evaluate_personal.py's job,
on recordings the layer never saw.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import personal  # noqa: E402

CLASSES = ["A", "B", "C", "N", "S", "space", "del"]

failures = []


def check(name: str, condition: bool, detail: str = "") -> None:
    if condition:
        print(f"PASS {name}")
    else:
        failures.append(name)
        print(f"FAIL {name}{'  ' + detail if detail else ''}")


def vector(seed: int, anchor: list[float]) -> list[float]:
    return [anchor[i] + math.sin(seed * 7.3 + i) * 0.01 for i in range(63)]


N_ANCHOR = [0.0] * 63
S_ANCHOR = [1.5] * 63
FAR_ANCHOR = [40.0] * 63

calibration = []
for hold in range(4):
    calibration.append(("N", vector(hold, N_ANCHOR)))
    calibration.append(("S", vector(hold + 10, S_ANCHOR)))

layer = personal.build(calibration)
check("build returns a layer", layer is not None)
if layer is None:
    raise SystemExit(1)

check("build keeps only calibrated letters", layer["classes"] == ["N", "S"], str(layer["classes"]))
check("build counts both letters twice", layer["counts"] == {"N": 4, "S": 4}, str(layer["counts"]))
check("expected distance is finite", math.isfinite(layer["expected"]) and layer["expected"] > 0)


def distribution(values) -> bool:
    return abs(sum(values) - 1.0) < 1e-9 and all(value >= 0 for value in values)


# The measured failure: the base model reads this hand's N as S, confidently.
base_wrong = [0.01, 0.01, 0.01, 0.02, 0.90, 0.03, 0.02]
fixed = personal.apply(CLASSES, base_wrong, layer, vector(99, N_ANCHOR))
check("a calibrated N overrides the base model's S", fixed[CLASSES.index("N")] > 0.7,
      f"N={fixed[CLASSES.index('N')]:.3f} S={fixed[CLASSES.index('S')]:.3f}")
check("the override is still a distribution", distribution(fixed), f"sum={sum(fixed):.6f}")

# A hand from another signer is nowhere near either centroid: leave the base alone.
base_other = [0.0, 0.98, 0.0, 0.0, 0.01, 0.0, 0.01]
untouched = personal.apply(CLASSES, base_other, layer, vector(99, FAR_ANCHOR))
check("a rejected frame keeps the base prediction",
      untouched[CLASSES.index("B")] == base_other[1] and untouched[CLASSES.index("S")] == base_other[4],
      f"{untouched}")

# No mass on calibrated letters means nothing to redistribute, so nothing moves.
base_none = [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]
kept = personal.apply(CLASSES, base_none, layer, vector(99, N_ANCHOR))
check("a base with no calibrated mass is unchanged", kept == base_none, f"{kept}")

# Uncalibrated letters never lose mass to calibrated ones.
shifted = personal.apply(CLASSES, base_other, layer, vector(5, N_ANCHOR))
check("uncalibrated letters keep their probabilities",
      all(abs(shifted[i] - base_other[i]) < 1e-12 for i in range(7) if CLASSES[i] not in layer["classes"]),
      f"{shifted}")

# Two letters with a single hold each cannot define anything.
check("one hold per letter is not enough", personal.build([("N", N_ANCHOR), ("S", S_ANCHOR)]) is None)
check("a single letter is not enough",
      personal.build([("N", vector(i, N_ANCHOR)) for i in range(6)]) is None)

# Two holds per letter is the fastest supported calibration, and must fit.
two = personal.build([
    ("N", vector(0, N_ANCHOR)), ("N", vector(1, N_ANCHOR)),
    ("S", vector(0, S_ANCHOR)), ("S", vector(1, S_ANCHOR)),
])
check("two holds per letter is enough", two is not None and two["classes"] == ["N", "S"])
if two is not None:
    rescued = personal.apply(CLASSES, base_wrong, two, vector(99, N_ANCHOR))
    check("two holds per letter still rescues a confident N", rescued[CLASSES.index("N")] > 0.7,
          f"N={rescued[CLASSES.index('N')]:.3f}")

# scores() must be a distribution over calibrated classes plus "other".
scores = personal.scores(layer, vector(1, N_ANCHOR))
check("scores sum to one", abs(sum(scores.values()) - 1.0) < 1e-9, str(sum(scores.values())))
check("scores cover every calibrated letter and other",
      set(scores) == {"N", "S", "other"}, str(set(scores)))

print()
if failures:
    print(f"FAIL: {len(failures)} check(s) failed: {', '.join(failures)}")
    raise SystemExit(1)
print("PASS: personal layer behaves as documented.")
