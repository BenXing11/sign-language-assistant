"""Unit checks for the personal correction layer.

    python scripts/test_personal.py

These use synthetic hands and a fake base model, so they prove the maths and the
safety rules, not that calibration helps a real person. That is
scripts/evaluate_personal.py's job, on recordings the layer never saw.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import personal  # noqa: E402

CLASSES = ["A", "B", "C", "M", "N", "S", "space", "del"]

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
M_ANCHOR = [0.5] * 63
S_ANCHOR = [1.5] * 63
FAR_ANCHOR = [40.0] * 63


def always(label: str):
    return lambda _vector: label


def near(anchor: list[float], label: str, limit: float = 0.5):
    """A fake base model that reads anything close to ``anchor`` as ``label``."""

    def predict(candidate):
        squared = sum((candidate[d] - anchor[d]) ** 2 for d in range(63))
        return label if squared < limit * limit * 63 else "B"

    return predict


calibration = []
for hold in range(4):
    calibration.append(("N", vector(hold, N_ANCHOR)))
    calibration.append(("S", vector(hold + 10, S_ANCHOR)))

# The measured failure: the base reads this hand's N as S, every hold.
layer = personal.build(calibration, predict_base=always("S"))
check("build returns a layer", layer is not None)
if layer is None:
    raise SystemExit(1)

check("build keeps only calibrated letters", layer["classes"] == ["N", "S"], str(layer["classes"]))
check("build counts every hold", layer["counts"] == {"N": 4, "S": 4}, str(layer["counts"]))
check("expected distance is finite", math.isfinite(layer["expected"]) and layer["expected"] > 0)
check("the layer carries its gate", layer["gate"] == personal.GATE)

# Every N hold read as S becomes S -> N. S read as S is correct, so no entry.
check("the map holds the measured confusion", layer["corrections"] == {"S": ["N"]},
      str(layer["corrections"]))

check("distances cover every calibrated letter",
      set(personal.distances(layer, vector(99, N_ANCHOR))) == {"N", "S"})


def distribution(values) -> bool:
    return abs(sum(values) - 1.0) < 1e-9 and all(value >= 0 for value in values)


base_wrong = [0.01, 0.01, 0.01, 0.0, 0.02, 0.90, 0.03, 0.02]
fixed = personal.apply(CLASSES, base_wrong, layer, vector(99, N_ANCHOR))
check("a calibrated N overrides the base model's S", fixed[CLASSES.index("N")] > 0.7,
      f"N={fixed[CLASSES.index('N')]:.3f} S={fixed[CLASSES.index('S')]:.3f}")
check("the correction is still a distribution", distribution(fixed), f"sum={sum(fixed):.6f}")

# A hand from another signer is nowhere near the centroid: leave the base alone,
# even though its top class is a correction key.
base_other = [0.0, 0.98, 0.0, 0.0, 0.0, 0.01, 0.0, 0.01]
untouched = personal.apply(CLASSES, base_other, layer, vector(99, FAR_ANCHOR))
check("a frame outside the gate keeps the base prediction", untouched == base_other, f"{untouched}")

# A base prediction that is not a correction key is never touched.
base_b = [0.0, 0.97, 0.0, 0.0, 0.0, 0.02, 0.0, 0.01]
kept = personal.apply(CLASSES, base_b, layer, vector(99, N_ANCHOR))
check("an unmapped base prediction is unchanged", kept == base_b, f"{kept}")

# The base already says N: N is not a key, so nothing moves. Calibration only
# fixes what the shipped model got wrong, never what it got right.
base_right = [0.0, 0.01, 0.0, 0.0, 0.93, 0.04, 0.0, 0.02]
right = personal.apply(CLASSES, base_right, layer, vector(99, N_ANCHOR))
check("a correct base prediction is unchanged", right == base_right, f"{right}")

# Uncalibrated letters keep their probability.
check("uncalibrated letters keep their probabilities",
      all(abs(fixed[i] - base_wrong[i]) < 1e-12 for i in range(len(CLASSES)) if CLASSES[i] not in layer["classes"]))

# Mass moves, it is not created: the gain on the target equals the loss on S.
check("the correction conserves mass",
      abs((fixed[CLASSES.index("N")] - base_wrong[CLASSES.index("N")]) -
          (base_wrong[CLASSES.index("S")] - fixed[CLASSES.index("S")])) < 1e-12)

# --- the majority rule for the map -----------------------------------------

def build_map(tops: list[str]) -> dict:
    """Fit N and S, with N's holds read as ``tops`` and S's read correctly."""
    rows = [("N", vector(index, N_ANCHOR)) for index in range(len(tops))]
    rows += [("S", vector(10, S_ANCHOR)), ("S", vector(11, S_ANCHOR))]
    queue = list(tops) + ["S", "S"]

    def predict(_candidate):
        return queue.pop(0)

    return personal.build(rows, predict_base=predict)["corrections"]


majority = build_map(["S", "S", "C"])
check("two wrong holds out of three make a correction", majority == {"S": ["N"]}, str(majority))
split_three = build_map(["S", "C", "B"])
check("a three-way split makes no correction", split_three == {}, str(split_three))
both = build_map(["S", "S"])
check("two holds that agree make a correction", both == {"S": ["N"]}, str(both))
split = build_map(["S", "C"])
check("two holds that disagree do not", split == {}, str(split))

# --- more than one letter misread the same way -----------------------------

multi = []
for hold in range(3):
    multi.append(("M", vector(hold, M_ANCHOR)))
    multi.append(("N", vector(hold + 10, N_ANCHOR)))
    multi.append(("S", vector(hold + 20, S_ANCHOR)))
multi_layer = personal.build(multi, predict_base=always("S"))
check("one wrong label can map to several letters",
      multi_layer is not None and multi_layer["corrections"] == {"S": ["M", "N"]},
      str(multi_layer["corrections"] if multi_layer else None))
if multi_layer is not None:
    base_s = [0.0, 0.0, 0.0, 0.01, 0.01, 0.96, 0.01, 0.01]
    near_m = personal.apply(CLASSES, base_s, multi_layer, vector(99, M_ANCHOR))
    near_n = personal.apply(CLASSES, base_s, multi_layer, vector(99, N_ANCHOR))
    check("the nearer centroid wins the S -> M/N choice",
          near_m[CLASSES.index("M")] > 0.7 and near_n[CLASSES.index("N")] > 0.7,
          f"M={near_m[CLASSES.index('M')]:.3f} N={near_n[CLASSES.index('N')]:.3f}")

# --- not enough data -------------------------------------------------------

check("one hold per letter is not enough",
      personal.build([("N", N_ANCHOR), ("S", S_ANCHOR)], predict_base=always("S")) is None)
check("a single letter is not enough",
      personal.build([("N", vector(i, N_ANCHOR)) for i in range(6)], predict_base=always("S")) is None)

# Two holds per letter is the fastest supported calibration, and must fit.
two = personal.build([
    ("N", vector(0, N_ANCHOR)), ("N", vector(1, N_ANCHOR)),
    ("S", vector(0, S_ANCHOR)), ("S", vector(1, S_ANCHOR)),
], predict_base=always("S"))
check("two holds per letter is enough", two is not None and two["classes"] == ["N", "S"])
if two is not None:
    rescued = personal.apply(CLASSES, base_wrong, two, vector(99, N_ANCHOR))
    check("two holds per letter still rescues a confident N", rescued[CLASSES.index("N")] > 0.7,
          f"N={rescued[CLASSES.index('N')]:.3f}")

# Without the base model there is nothing to correct, and apply must not guess.
blind = personal.build(calibration)
check("a layer without a base model has no corrections",
      blind is not None and blind["corrections"] == {}, str(blind["corrections"] if blind else None))
if blind is not None:
    check("a layer without a base model leaves frames alone",
          personal.apply(CLASSES, base_wrong, blind, vector(99, N_ANCHOR)) == base_wrong)

print()
if failures:
    print(f"FAIL: {len(failures)} check(s) failed: {', '.join(failures)}")
    raise SystemExit(1)
print("PASS: personal correction layer behaves as documented.")
