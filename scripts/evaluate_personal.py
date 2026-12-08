"""Measure the personal layer on recordings it was not fitted on.

    python scripts/evaluate_personal.py
    python scripts/evaluate_personal.py --calibration data/calibration/*.json \
                                        --test data/webcam/*.json

Two folders, two jobs:

    data/calibration/  the recordings the personal layer learns from
    data/webcam/       the recordings it is scored on, never fitted on

Both come from /calibrate or /record, one file per session. Keeping a whole
session out of calibration is the point: a random split of near-identical holds
from the same minute measures memorisation, not whether the layer works on the
next thing the signer does.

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

from mlp_model import load_model, forward  # noqa: E402
from normalize import NORMALIZER  # noqa: E402
import personal  # noqa: E402

REPORT = ROOT / "eval" / "personal_report.json"
SCHEMA = "slr-samples/1"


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
        return sorted(fallback.glob("*.json"))
    paths = []
    for pattern in patterns:
        candidate = Path(pattern)
        if candidate.is_absolute() or candidate.exists():
            paths.append(candidate)
        else:
            paths.extend(sorted(ROOT.glob(pattern)))
    return sorted({path.resolve() for path in paths})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", nargs="*", default=[],
                        help="recordings the layer learns from (default data/calibration/*.json)")
    parser.add_argument("--test", nargs="*", default=[],
                        help="recordings to score (default data/webcam/*.json)")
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
    if overlap:
        print(f"WARNING: {', '.join(sorted(overlap))} is used for both calibration and test.")
        print("         That measures memorisation, not the layer. Keep a session out.")

    calibration_rows = personal.read_samples(calibration_payloads)
    test_rows = personal.read_samples(test_payloads)

    model = load_model()
    classes = model["classes"]
    known = {label for label in classes}
    calibration_rows = [row for row in calibration_rows if row["label"] in known]
    test_rows = [row for row in test_rows if row["label"] in known]

    layer = personal.build([(row["label"], row["vector"]) for row in calibration_rows])
    if layer is None:
        print("Calibration does not cover two or more letters with at least "
              f"{personal.MIN_SAMPLES} holds each. Nothing to measure.")
        return 1

    per_class: dict[str, dict] = {}
    confusion: dict[str, Counter] = defaultdict(Counter)
    base_hit = personal_hit = changed = 0
    calibrated_test = 0

    for row in test_rows:
        truth = row["label"]
        base = forward(model, row["vector"])
        base_index = max(range(len(base)), key=base.__getitem__)
        blended = personal.apply(classes, base, layer, row["vector"])
        personal_index = max(range(len(blended)), key=blended.__getitem__)

        base_label = classes[base_index]
        personal_label = classes[personal_index]
        ok_base = base_label == truth
        ok_personal = personal_label == truth
        base_hit += int(ok_base)
        personal_hit += int(ok_personal)
        changed += int(base_label != personal_label)
        calibrated_test += int(truth in layer["classes"])

        confusion[truth][personal_label] += 1
        entry = per_class.setdefault(
            truth, {"support": 0, "base_correct": 0, "personal_correct": 0, "calibrated": truth in layer["classes"]}
        )
        entry["support"] += 1
        entry["base_correct"] += int(ok_base)
        entry["personal_correct"] += int(ok_personal)

    total = len(test_rows)
    for entry in per_class.values():
        support = entry["support"]
        entry["base_accuracy"] = round(entry["base_correct"] / support, 4) if support else None
        entry["personal_accuracy"] = round(entry["personal_correct"] / support, 4) if support else None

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
        "accuracy": {
            "base": round(base_hit / total, 4) if total else None,
            "personal": round(personal_hit / total, 4) if total else None,
            "changed_predictions": changed,
            "leaky": bool(overlap),
        },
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
        },
        "model": {
            "name": model.get("name"),
            "version": model.get("version"),
            "dataset_test_accuracy": (model.get("accuracy") or {}).get("test"),
        },
        "normalizer": NORMALIZER,
        "caveat": (
            "One person, one camera. A gain here shows the layer learned this hand; it says "
            "nothing about other signers, and a layer fitted on the same session it is scored "
            "on would overstate it, which is why the two folders are kept apart."
        ),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"calibration : {len(calibration_rows)} holds from {len(calibration_payloads)} file(s), "
          f"{len(layer['classes'])} letters")
    print(f"test        : {total} holds from {len(test_payloads)} file(s)")
    print(f"base        : {report['accuracy']['base']:.1%}")
    print(f"personal    : {report['accuracy']['personal']:.1%}   "
          f"({changed} predictions changed)")
    if report["accuracy"]["leaky"]:
        print("NOTE: calibration and test overlap, so these numbers are optimistic.")

    print("\nletter  holds  base  personal")
    for label, entry in report["per_class"].items():
        mark = "" if entry["calibrated"] else "  (not calibrated)"
        print(f"  {label:>5} {entry['support']:>5}  {entry['base_accuracy']:>4.0%}  "
              f"{entry['personal_accuracy']:>4.0%}{mark}")

    worst = sorted(
        (label for label, entry in report["per_class"].items() if entry["personal_accuracy"] is not None),
        key=lambda label: report["per_class"][label]["personal_accuracy"],
    )[:5]
    print("\nweakest personalised: " + ", ".join(
        f"{label} {report['per_class'][label]['personal_accuracy']:.0%}" for label in worst
    ))
    print(f"wrote {REPORT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
