"""Score the classifier on the project owner's own webcam recordings.

    python scripts/evaluate_webcam.py data/webcam/*.json
    python scripts/evaluate_webcam.py            # same, if data/webcam exists

The recordings come from /record: export JSON, drop the file into
data/webcam/. They are the only honest test of whether the dataset model works
on a different signer, different camera and a real room, so this script keeps
its numbers in eval/webcam_report.json, which the evaluation page reads in a
separate card from the dataset hold-out.

Nothing here writes into the training data. These samples are never used to fit
anything; if they were, the number would stop meaning anything.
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

from mlp_model import load_model, predict  # noqa: E402
from normalize import NORMALIZER  # noqa: E402

REPORT = ROOT / "eval" / "webcam_report.json"
SCHEMA = "slr-samples/1"


def read_recordings(paths: list[Path]) -> list[dict]:
    samples: list[dict] = []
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
        for sample in payload.get("samples", []):
            sample["_file"] = path.name
            samples.append(sample)
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="confidence below this counts as 'not sure'")
    args = parser.parse_args()

    paths = args.files
    if not paths:
        folder = ROOT / "data" / "webcam"
        paths = sorted(folder.glob("*.json"))
        if not paths:
            raise SystemExit(
                "No recordings. Record samples at /record, export JSON, and save the file "
                "into data/webcam/ (or pass the file path directly)."
            )

    model = load_model()
    samples = read_recordings(paths)

    letters = [s for s in samples if s.get("kind") == "letter"]
    words = [s for s in samples if s.get("kind") == "word"]

    if not letters:
        raise SystemExit("No letter samples in those files.")

    classes = model["classes"]
    unknown = sorted({s["label"] for s in letters if s["label"] not in classes})
    if unknown:
        print(f"ignoring labels the model cannot output: {unknown}")
    letters = [s for s in letters if s["label"] in classes]

    per_class: dict[str, dict] = {}
    counts: dict[str, Counter] = defaultdict(Counter)
    confidences: list[float] = []
    unsure = 0

    for sample in letters:
        frames = [frame for frame in (sample.get("frames") or []) if frame and len(frame) == 63]
        if not frames:
            continue
        # Score the hold, not its first frame. The first frame is often still
        # moving into the shape, and scripts/evaluate_personal.py averages the
        # same way, so one hold must mean one handshape in both reports.
        vector = [sum(frame[d] for frame in frames) / len(frames) for d in range(63)]
        label, probability = predict(model, vector)
        truth = sample["label"]
        counts[truth][label] += 1
        confidences.append(probability)
        if probability < args.threshold:
            unsure += 1

    total = sum(sum(row.values()) for row in counts.values())
    correct = sum(row[truth] for truth, row in counts.items())

    for truth, row in counts.items():
        support = sum(row.values())
        hit = row[truth]
        per_class[truth] = {
            "support": support,
            "correct": hit,
            "accuracy": round(hit / support, 4) if support else None,
        }

    confusions = [
        {"truth": truth, "predicted_as": predicted, "count": count}
        for truth, row in counts.items()
        for predicted, count in row.items()
        if predicted != truth and count
    ]
    confusions.sort(key=lambda item: -item["count"])

    expected = [label for label in classes if label not in ("space", "del")]
    missing = [label for label in expected if label not in counts]

    report = {
        "measured_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "recordings exported from /record by the project owner",
        "files": sorted({sample["_file"] for sample in letters}),
        "samples": total,
        "accuracy": {"overall": round(correct / total, 4) if total else None},
        "coverage": {
            "letters_recorded": len(per_class),
            "letters_total": len(expected),
            "missing": missing,
            "word_samples_ignored": len(words),
        },
        "confidence": {
            "mean": round(sum(confidences) / len(confidences), 4) if confidences else None,
            "below_threshold": unsure,
            "threshold": args.threshold,
        },
        "per_class": per_class,
        "confusions": confusions[:20],
        "model": {
            "name": model.get("name"),
            "version": model.get("version"),
            "dataset_test_accuracy": (model.get("accuracy") or {}).get("test"),
        },
        "normalizer": NORMALIZER,
        "caveat": (
            "One person, one camera, one room, and a small number of samples. These recordings "
            "were never part of training. Treat the number as a rough signal about this setup, "
            "not as a benchmark of sign language recognition."
        ),
    }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(f"{total} webcam letter samples from {len(report['files'])} file(s)")
    print(f"overall      : {report['accuracy']['overall']:.1%}")
    print(f"mean confidence: {report['confidence']['mean']:.3f} "
          f"({unsure} below {args.threshold})")
    if missing:
        print(f"not recorded : {', '.join(missing)}")
    weakest = sorted((k for k in per_class if per_class[k]["accuracy"] is not None),
                     key=lambda k: per_class[k]["accuracy"])[:6]
    print("weakest      : " + ", ".join(f"{k} {per_class[k]['accuracy']:.0%}" for k in weakest))
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
