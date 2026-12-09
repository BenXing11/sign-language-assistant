"""Measure the personal correction layer on recordings it was not fitted on.

    python scripts/evaluate_personal.py
    python scripts/evaluate_personal.py --calibration data/calibration/*.json \\
                                        --test "data/webcam/<session>.json"

Two folders, two jobs:

    data/calibration/  the recordings the layer learns from
    data/webcam/       the recordings it is scored on, never fitted on

Both come from /calibrate or /record, one file per session. Keeping a whole
session out of calibration is the point: a random split of near-identical holds
from the same minute measures memorisation, not whether the layer works on the
next thing the signer does.

The report separates the two directions that matter. ``fixed`` is a base mistake
the layer corrected; ``broken`` is a base answer it ruined. A layer that fixes
nine and breaks none is useful. A layer that fixes nine and breaks four is not,
and the old 24-letter softmax layer did exactly that, so this script prints both
and refuses to hide the second behind an average.

It also scores the dataset signer's hold-out frames with the same fitted layer:
those hands must pass through untouched, and ``fallback.changed`` says whether
they did.

The result goes to eval/personal_report.json, which the evaluation page reads
next to the dataset and webcam numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from mlp_model import load_model, forward  # noqa: E402
from normalize import NORMALIZER  # noqa: E402
import personal  # noqa: E402

REPORT = ROOT / "eval" / "personal_report.json"
SCHEMA = "slr-samples/1"
LANDMARKS = ROOT / "data" / "landmarks" / "letters.npz"
# scripts/train_letters.py's default seed; the split is replayed so the fallback
# check scores exactly the frames the model was not trained on.
DATASET_SEED = 20261208

# The app's typing rule, mirrored from web/js/gate.js and tested by
# scripts/test_gate.mjs. Scoring a hold's average answers "is the shape right";
# this answers "would the app type it", which is the number a user experiences.
TYPED_HOLD_FRAMES = 6
TYPED_CONFIDENCE = 0.62


def read(paths: list[Path]) -> list[dict]:
    payloads = []
    for path in paths:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as error:
            raise SystemExit(f"{path} is not valid JSON: {error}")
        if payload.get("schema") != SCHEMA:
            raise SystemExit(f"{path} has schema {payload.get('schema')!r}, expected {SCHEMA!r}")
        if payload.get("normalizer") != NORMALIZER:
            raise SystemExit(
                f"{path} was recorded with normalizer {payload.get('normalizer')!r}, "
                f"but the model expects {NORMALIZER!r}. Re-record with the current app."
            )
        payload["_file"] = path.name
        payloads.append(payload)
    return payloads


def resolve(patterns: list[str], fallback: Path) -> list[Path]:
    if not patterns:
        return sorted(path for path in fallback.glob("*.json") if path.is_file())
    paths = []
    for pattern in patterns:
        candidate = Path(pattern)
        if candidate.is_absolute() or candidate.exists():
            paths.append(candidate)
        else:
            paths.extend(sorted(ROOT.glob(pattern)))
    return sorted({path.resolve() for path in paths})


def score(rows: list[dict], classes: list[str], base_probs: list[list[float]], layer: dict) -> dict:
    """Top-1 tallies for one layer over rows whose base probabilities are known."""
    base_hit = personal_hit = changed = fixed = broken = 0
    for row, base in zip(rows, base_probs):
        truth = row["label"]
        corrected = personal.apply(classes, base, layer, row["vector"])
        base_label = classes[max(range(len(base)), key=base.__getitem__)]
        personal_label = classes[max(range(len(corrected)), key=corrected.__getitem__)]
        ok_base = base_label == truth
        ok_personal = personal_label == truth
        base_hit += int(ok_base)
        personal_hit += int(ok_personal)
        changed += int(base_label != personal_label)
        fixed += int(not ok_base and ok_personal)
        broken += int(ok_base and not ok_personal)
    total = len(rows)
    return {
        "base_correct": base_hit,
        "personal_correct": personal_hit,
        "changed": changed,
        "fixed": fixed,
        "broken": broken,
        "base": round(base_hit / total, 4) if total else None,
        "personal": round(personal_hit / total, 4) if total else None,
    }


def sample_ids(payloads: list[dict]) -> set[str]:
    """The holds' own ids, so overlap is detected by content, not only by name.

    Two files can be the same take saved twice under different names, or one can
    be a superset of the other. Comparing names alone would publish a leaky
    score in both cases.
    """
    return {
        sample["id"]
        for payload in payloads
        for sample in payload.get("samples", [])
        if isinstance(sample.get("id"), str)
    }


def read_holds(payloads: list[dict]) -> list[dict]:
    """Every letter hold with its frames kept, for the typing simulation."""
    holds = []
    for payload in payloads:
        for sample in payload.get("samples", []):
            if sample.get("kind") not in (None, "letter"):
                continue
            frames = [frame for frame in sample.get("frames", []) if frame and len(frame) == 63]
            if frames:
                holds.append({"label": sample["label"], "frames": frames})
    return holds


def typed_letter(
    classes: list[str],
    layer: dict | None,
    frames: list[list[float]],
    base_probs: list[list[float]],
) -> str | None:
    """The letter the app would type from one hold, or None if it types nothing.

    Mirrors web/js/gate.js: the same class must win TYPED_HOLD_FRAMES frames in
    a row at or above TYPED_CONFIDENCE. Each recording is one attempt, so the
    first commit is the answer the user would see.
    """
    candidate = None
    hold = 0
    for frame, base in zip(frames, base_probs):
        probabilities = personal.apply(classes, base, layer, frame) if layer else base
        index = max(range(len(probabilities)), key=probabilities.__getitem__)
        if probabilities[index] < TYPED_CONFIDENCE:
            candidate = None
            hold = 0
            continue
        label = classes[index]
        if label == candidate:
            hold += 1
        else:
            candidate = label
            hold = 1
        if hold >= TYPED_HOLD_FRAMES:
            return label
    return None


def typed_score(
    model: dict,
    classes: list[str],
    holds: list[dict],
    layer: dict | None,
) -> dict:
    """Score every hold the way the live page would: frame by frame, then type."""
    total = len(holds)
    too_short = sum(1 for hold in holds if len(hold["frames"]) < TYPED_HOLD_FRAMES)
    tally = {name: Counter() for name in ("base", "personal")}
    readings = {name: Counter() for name in ("base", "personal")}
    fixed = broken = 0

    for hold in holds:
        truth = hold["label"]
        base_probs = [forward(model, frame) for frame in hold["frames"]]
        base_typed = typed_letter(classes, None, hold["frames"], base_probs)
        personal_typed = typed_letter(classes, layer, hold["frames"], base_probs)

        for name, typed in (("base", base_typed), ("personal", personal_typed)):
            if typed is None:
                tally[name]["nothing"] += 1
            elif typed == truth:
                tally[name]["correct"] += 1
            else:
                tally[name]["wrong"] += 1
                readings[name][f"{truth}->{typed}"] += 1

        fixed += int(base_typed != truth and personal_typed == truth)
        broken += int(base_typed == truth and personal_typed != truth)

    def block(name: str) -> dict:
        counts = tally[name]
        return {
            "correct": counts["correct"],
            "wrong": counts["wrong"],
            "nothing": counts["nothing"],
            "accuracy": round(counts["correct"] / total, 4) if total else None,
            "wrong_readings": [
                {"truth": pair.split("->")[0], "typed": pair.split("->")[1], "count": count}
                for pair, count in readings[name].most_common()
            ],
        }

    return {
        "rule": (
            f"the same class must win {TYPED_HOLD_FRAMES} frames in a row at "
            f"{TYPED_CONFIDENCE:.2f}, then the gate locks until the shape changes "
            f"(web/js/gate.js)"
        ),
        "holds": total,
        "hold_frames": TYPED_HOLD_FRAMES,
        "holds_too_short": too_short,
        "confidence": TYPED_CONFIDENCE,
        "base": block("base"),
        "personal": block("personal"),
        "fixed": fixed,
        "broken": broken,
    }


def dataset_holdout() -> list[dict] | None:
    """The dataset signer's hold-out frames, replayed from train_letters.py's split.

    A layer fitted on one person must not rewrite another person's hands, so
    these frames are the false-fire test. Any change here is a change to a
    different signer, which is exactly what the gate must refuse.
    """
    if not LANDMARKS.exists():
        return None

    bundle = np.load(LANDMARKS, allow_pickle=True)
    features = bundle["X"].astype(np.float32)
    targets = bundle["y"].astype(np.int64)
    labels = [str(label) for label in bundle["labels"]]

    rng = np.random.default_rng(DATASET_SEED)
    order = rng.permutation(len(features))
    holdout = order[: int(len(features) * 0.15)]

    return [
        {"label": labels[targets[index]], "vector": [float(value) for value in features[index]]}
        for index in holdout
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", nargs="*", default=[],
                        help="recordings the layer learns from (default data/calibration/*.json)")
    parser.add_argument("--test", nargs="*", default=[],
                        help="recordings to score (default data/webcam/*.json)")
    parser.add_argument("--gate-sweep", nargs="*", type=float,
                        default=[1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.3, 2.5, 3.0, 4.0],
                        help="gates to also score, so the shipped constant is checkable")
    args = parser.parse_args()

    calibration_paths = resolve(args.calibration, ROOT / "data" / "calibration")
    test_paths = resolve(args.test, ROOT / "data" / "webcam")

    if not calibration_paths:
        print("No calibration recordings. Open /calibrate, record the alphabet, save the JSON")
        print("into data/calibration/ (or pass --calibration).")
        return 1
    if not test_paths:
        print("No test recordings. Save a separate session into data/webcam/ (or pass --test).")
        return 1

    calibration_payloads = read(calibration_paths)
    test_payloads = read(test_paths)

    overlap = {path.name for path in calibration_paths} & {path.name for path in test_paths}
    shared_ids = sample_ids(calibration_payloads) & sample_ids(test_payloads)
    leaky = bool(overlap or shared_ids)
    if overlap:
        print(f"WARNING: {', '.join(sorted(overlap))} is used for both calibration and test.")
    if shared_ids:
        print(f"WARNING: {len(shared_ids)} hold(s) appear in both calibration and test.")
    if leaky:
        print("         That measures memorisation, not the layer. Keep a session out.")
    if len(test_paths) > 1:
        print(f"NOTE: {len(test_paths)} test sessions are pooled into one score "
              f"({', '.join(sorted(path.name for path in test_paths))}); the report lists them.")

    calibration_rows = personal.read_samples(calibration_payloads)
    test_rows = personal.read_samples(test_payloads)

    model = load_model()
    classes = model["classes"]
    known = {label for label in classes}
    calibration_rows = [row for row in calibration_rows if row["label"] in known]
    test_rows = [row for row in test_rows if row["label"] in known]

    def predict_base(vector):
        logits = forward(model, vector)
        return classes[max(range(len(logits)), key=logits.__getitem__)]

    layer = personal.build(
        [(row["label"], row["vector"]) for row in calibration_rows],
        predict_base=predict_base,
    )
    if layer is None:
        print("Calibration does not cover two or more letters with at least "
              f"{personal.MIN_SAMPLES} holds each. Nothing to measure.")
        return 1

    per_class: dict[str, dict] = {}
    confusion: dict[str, Counter] = defaultdict(Counter)
    base_hit = personal_hit = changed = 0
    fixed = broken = 0
    calibrated_test = 0

    test_base = [forward(model, row["vector"]) for row in test_rows]
    typed = typed_score(model, classes, read_holds(test_payloads), layer)

    for row, base in zip(test_rows, test_base):
        truth = row["label"]
        base_index = max(range(len(base)), key=base.__getitem__)
        corrected = personal.apply(classes, base, layer, row["vector"])
        personal_index = max(range(len(corrected)), key=corrected.__getitem__)

        base_label = classes[base_index]
        personal_label = classes[personal_index]
        ok_base = base_label == truth
        ok_personal = personal_label == truth
        base_hit += int(ok_base)
        personal_hit += int(ok_personal)
        changed += int(base_label != personal_label)
        fixed += int(not ok_base and ok_personal)
        broken += int(ok_base and not ok_personal)
        calibrated_test += int(truth in layer["classes"])

        confusion[truth][personal_label] += 1
        entry = per_class.setdefault(
            truth,
            {
                "support": 0,
                "base_correct": 0,
                "personal_correct": 0,
                "calibrated": truth in layer["classes"],
            },
        )
        entry["support"] += 1
        entry["base_correct"] += int(ok_base)
        entry["personal_correct"] += int(ok_personal)

    total = len(test_rows)
    for entry in per_class.values():
        support = entry["support"]
        entry["base_accuracy"] = round(entry["base_correct"] / support, 4) if support else None
        entry["personal_accuracy"] = round(entry["personal_correct"] / support, 4) if support else None

    other_signer = dataset_holdout()
    other_base = [forward(model, row["vector"]) for row in other_signer] if other_signer else []
    fallback = None
    if other_signer:
        result = score(other_signer, classes, other_base, layer)
        fallback = {
            "signer": "the ASL Alphabet dataset signer, not the calibration signer",
            "frames": len(other_signer),
            "base": result["base"],
            "personal": result["personal"],
            "changed": result["changed"],
        }

    # Is the shipped gate a knife-edge? Score the same layer at nearby gates,
    # on both hands. One gate that fixes nine and breaks none while its
    # neighbours collapse is a tuned constant. The spread also shows where the
    # other signer starts being touched, which is the real upper bound.
    sweep = []
    for gate in args.gate_sweep:
        probe = dict(layer, gate=float(gate))
        result = score(test_rows, classes, test_base, probe)
        other = score(other_signer, classes, other_base, probe) if other_signer else None
        sweep.append({
            "gate": float(gate),
            **result,
            "other_signer_changed": other["changed"] if other else None,
        })

    base_percent = f"{base_hit / total:.1%}" if total else "unknown"
    personal_percent = f"{personal_hit / total:.1%}" if total else "unknown"

    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "recordings exported from /calibrate and /record by the project owner",
        "calibration": {
            "files": sorted(path.name for path in calibration_paths),
            "holds": len(calibration_rows),
            "letters": layer["classes"],
            "holds_per_letter": layer["counts"],
        },
        "test": {
            "files": sorted(path.name for path in test_paths),
            "holds": total,
            "calibrated_holds": calibrated_test,
        },
        "corrections": layer["corrections"],
        "accuracy": {
            "base": round(base_hit / total, 4) if total else None,
            "personal": round(personal_hit / total, 4) if total else None,
            "changed_predictions": changed,
            "fixed": fixed,
            "broken": broken,
            "leaky": leaky,
        },
        "typed": typed,
        "fallback": fallback,
        "gate_sweep": sweep,
        "per_class": dict(sorted(per_class.items())),
        "confusions": [
            {"truth": truth, "predicted_as": predicted, "count": count}
            for truth, row in confusion.items()
            for predicted, count in row.items()
            if predicted != truth and count
        ],
        "layer": {
            "version": layer["version"],
            "expected_distance": round(layer["expected"], 3),
            "gate": layer["gate"],
        },
        "model": {
            "name": model.get("name"),
            "version": model.get("version"),
            "dataset_test_accuracy": (model.get("accuracy") or {}).get("test"),
        },
        "normalizer": NORMALIZER,
        "caveat": (
            "One signer, one camera, two separate takes. Calibration fixes only the confusions it "
            "saw on this hand, so a wrong base reading that did not appear in the calibration "
            "session is left alone: "
            f"{base_percent} became {personal_percent}, not "
            "100%. It is only as good as the signs it was recorded with: a wrong shape teaches a "
            "wrong correction. A layer scored on the session it learned from would overstate "
            "itself, which is why the calibration and test recordings are kept apart. "
            "Hold-averaged accuracy is also not what the app types: the typed block replays the "
            "live gate frame by frame, and it can be lower because a hold can be right on average "
            "and still never gather enough steady frames to type."
        ),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"calibration : {len(calibration_rows)} holds from {len(calibration_payloads)} file(s), "
          f"{len(layer['classes'])} letters")
    print(f"corrections : {layer['corrections']}")
    print(f"test        : {total} holds from {len(test_payloads)} file(s)")
    print(f"base        : {report['accuracy']['base']:.1%}")
    print(f"personal    : {report['accuracy']['personal']:.1%}   "
          f"({changed} predictions changed, {fixed} fixed, {broken} broken)")
    print(f"typed       : base {typed['base']['correct']}/{typed['holds']} "
          f"({typed['base']['wrong']} wrong, {typed['base']['nothing']} nothing) -> "
          f"personal {typed['personal']['correct']}/{typed['holds']} "
          f"({typed['personal']['wrong']} wrong, {typed['personal']['nothing']} nothing)")
    if typed["holds_too_short"]:
        print(f"              {typed['holds_too_short']} hold(s) have fewer than "
              f"{TYPED_HOLD_FRAMES} frames and can never type; score holds, not single frames")
    if report["accuracy"]["leaky"]:
        print("NOTE: calibration and test overlap, so these numbers are optimistic.")
    if fallback:
        print(f"other signer: {fallback['frames']} frames  {fallback['base']:.2%} -> "
              f"{fallback['personal']:.2%}, {fallback['changed']} changed")
    print("\ngate  personal  fixed  broken  other signer changed")
    for item in sweep:
        mark = "  <- shipped" if item["gate"] == layer["gate"] else ""
        other = item["other_signer_changed"]
        print(f" {item['gate']:>4}  {item['personal']:>8.1%}  {item['fixed']:>5}  "
              f"{item['broken']:>6}  {('-' if other is None else other):>5}{mark}")

    print("\nletter  holds  base  personal  (changed)")
    for label, entry in report["per_class"].items():
        mark = "" if entry["calibrated"] else "  (not calibrated)"
        moved = entry["base_correct"] != entry["personal_correct"]
        print(f"  {label:>5} {entry['support']:>5}  {entry['base_accuracy']:>4.0%}  "
              f"{entry['personal_accuracy']:>4.0%}{'  <-- changed' if moved else ''}{mark}")

    worst = sorted(
        (label for label, entry in report["per_class"].items() if entry["personal_accuracy"] is not None),
        key=lambda label: report["per_class"][label]["personal_accuracy"],
    )[:5]
    print("\nweakest after calibration: " + ", ".join(
        f"{label} {report['per_class'][label]['personal_accuracy']:.0%}" for label in worst
    ))
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
