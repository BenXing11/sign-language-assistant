"""Read the recordings the local app saved, and say what actually happened.

    python scripts/session_report.py --list
    python scripts/session_report.py --report data/sessions/<file>.json
    python scripts/session_report.py --layer

This is the other half of the local save shortcut. Record on /calibrate or
/record, press Save, and the file appears in data/sessions/. `--list` shows what
arrived; `--report` explains one take hold by hold (the shipped model's reading,
how far it sits from the calibrated centroid, whether the gate would fire, and
what the app would type); `--layer` fits the layer from every calibration
session and scores every check session on its own, so a take is never averaged
with a different one.

Read-only: it writes no report and fits nothing into the repository. Published
numbers still come from scripts/evaluate_personal.py and /eval.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from mlp_model import load_model, forward  # noqa: E402
from normalize import NORMALIZER  # noqa: E402
import personal  # noqa: E402
from evaluate_personal import (  # noqa: E402
    read_holds,
    typed_letter,
    typed_score,
)

SESSIONS = ROOT / "data" / "sessions"
CALIBRATION = ROOT / "data" / "calibration"
SCHEMA = "slr-samples/1"
PURPOSES = ("calibration", "check")


def load(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise SystemExit(f"{path} is not valid JSON: {error}")
    if payload.get("schema") != SCHEMA:
        raise SystemExit(f"{path} has schema {payload.get('schema')!r}, expected {SCHEMA!r}")
    if payload.get("normalizer") != NORMALIZER:
        raise SystemExit(
            f"{path} was recorded with {payload.get('normalizer')!r}; this build is {NORMALIZER!r}"
        )
    payload["_file"] = path.name
    return payload


def read_log() -> dict[str, dict]:
    log = SESSIONS / "log.jsonl"
    entries: dict[str, dict] = {}
    if not log.exists():
        return entries
    for line in log.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("file"):
            entries[entry["file"]] = entry
    return entries


def purpose_of(name: str) -> str:
    parts = Path(name).stem.split("-")
    return parts[2] if len(parts) > 2 and parts[2] in PURPOSES else "unknown"


def session_files() -> list[Path]:
    if not SESSIONS.exists():
        return []
    return sorted(path for path in SESSIONS.glob("*.json") if path.is_file())


def calibration_files(extra: list[str]) -> list[Path]:
    paths = sorted(CALIBRATION.glob("*.json")) if CALIBRATION.exists() else []
    paths += [path for path in session_files() if purpose_of(path.name) == "calibration"]
    paths += [Path(item) for item in extra]
    return sorted({path.resolve() for path in paths})


def merged_payloads(paths: list[Path]) -> list[dict]:
    """Load several exports as one recording, dropping holds seen twice.

    The calibration page keeps every hold in this browser, so each Save writes
    the whole collection, not just what was recorded since the last save. An
    older export is therefore a subset of a newer one, and adding both files
    would weigh those holds twice. Holds carry an `id`; the first copy wins.
    """
    payloads = []
    seen: set[str] = set()
    for path in paths:
        payload = load(path)
        kept = []
        for sample in payload.get("samples", []):
            key = sample.get("id")
            if key:
                if key in seen:
                    continue
                seen.add(key)
            kept.append(sample)
        payload["samples"] = kept
        payloads.append(payload)
    return payloads


def build_layer(paths: list[Path], model: dict, classes: list[str]) -> dict | None:
    rows = personal.read_samples(merged_payloads(paths))
    rows = [row for row in rows if row["label"] in classes]

    def predict_base(vector):
        probabilities = forward(model, vector)
        return classes[max(range(len(probabilities)), key=probabilities.__getitem__)]

    return personal.build(
        [(row["label"], row["vector"]) for row in rows],
        predict_base=predict_base,
    )


def list_sessions() -> None:
    files = session_files()
    if not files:
        print(f"Nothing in {SESSIONS}. Record on /calibrate or /record and press Save.")
        return

    log = read_log()
    width = max(len(path.name) for path in files)
    print(f"{'file':<{width}}  purpose      holds  letters  captured")
    for path in files:
        payload = load(path)
        samples = [s for s in payload.get("samples", []) if s.get("kind") in (None, "letter")]
        labels = Counter(s.get("label") for s in samples)
        stamps = sorted(s.get("capturedAt") for s in samples if s.get("capturedAt"))
        captured = f"{stamps[0][11:16]}-{stamps[-1][11:16]}" if stamps else "?"
        note = log.get(path.name, {}).get("note") or path.stem.split("-", 3)[-1]
        print(
            f"{path.name:<{width}}  {purpose_of(path.name):<11}  {len(samples):>5}  "
            f"{len(labels):>7}  {captured}  {note}"
        )


def report(paths: list[Path], calibration: list[Path]) -> None:
    model = load_model()
    classes = model["classes"]
    layer = build_layer(calibration, model, classes) if calibration else None

    if layer:
        print(f"layer: {layer['version']}, fitted on {len(calibration)} session(s), "
              f"{len(layer['classes'])} letters, gate {layer['gate']}")
        print(f"map  : {layer['corrections']}")
    else:
        print("layer: none (no calibration session found); showing the shipped model only")

    for path in paths:
        payload = load(path)
        holds = [hold for hold in read_holds([payload]) if hold["label"] in classes]
        print(f"\n{path.name}  {len(holds)} hold(s)  purpose {purpose_of(path.name)}")
        if layer:
            print("  truth  base (p)    nearest mapped target   gate        typed (before -> after)")
        else:
            print("  truth  base (p)    typed")

        for hold in holds:
            truth = hold["label"]
            frames = hold["frames"]
            mean = [sum(frame[d] for frame in frames) / len(frames) for d in range(63)]
            base = forward(model, mean)
            base_top = classes[max(range(len(base)), key=base.__getitem__)]
            base_prob = base[classes.index(base_top)]
            base_probs = [forward(model, frame) for frame in frames]
            base_typed = typed_letter(classes, None, frames, base_probs)

            detail = ""
            layered_typed = base_typed
            corrected_top = base_top
            verdict = ""

            if layer:
                measured = personal.distances(layer, mean)
                targets = layer["corrections"].get(base_top)
                if targets:
                    target = min(
                        (label for label in targets if label in measured),
                        key=measured.__getitem__,
                        default=None,
                    )
                    if target:
                        ratio = measured[target] / max(layer["expected"], 1e-9)
                        base_distance = measured.get(base_top)
                        threshold = layer["gate"] * max(layer["expected"], 1e-9)
                        if measured[target] > threshold:
                            verdict = f"rejected {ratio:.2f}x"
                        elif base_distance is not None and measured[target] >= base_distance:
                            verdict = f"not closer {ratio:.2f}x"
                        else:
                            verdict = f"fires {ratio:.2f}x"
                        detail = f"{target} {ratio:5.2f}x {verdict:<18}"
                out = personal.apply(classes, base, layer, mean)
                corrected_top = classes[max(range(len(out)), key=out.__getitem__)]
                layered_typed = typed_letter(classes, layer, frames, base_probs)

            marker = ""
            if base_top != truth:
                marker += "  base wrong"
            if corrected_top != truth:
                marker += "  after wrong"

            if layer:
                print(
                    f"  {truth:>5}  {base_top:<5} ({base_prob:.2f})  {detail:<28}  "
                    f"{str(base_typed):<5} -> {str(layered_typed):<5}{marker}"
                )
            else:
                print(
                    f"  {truth:>5}  {base_top:<5} ({base_prob:.2f})  {str(base_typed):<5}{marker}"
                )


def layer_report(extra: list[str]) -> None:
    model = load_model()
    classes = model["classes"]
    calibration = calibration_files(extra)
    checks = [path for path in session_files() if purpose_of(path.name) == "check"]

    if not calibration:
        print("No calibration sessions. Record on /calibrate first.")
        return
    if not checks:
        print("No check sessions. Record a take on /record and press Save.")
        return

    layer = build_layer(calibration, model, classes)
    if layer is None:
        print("Not enough calibration holds to fit a layer.")
        return

    calibration_ids = {
        sample.get("id")
        for payload in merged_payloads(calibration)
        for sample in payload.get("samples", [])
        if sample.get("id")
    }

    print(f"calibration: {len(layer['classes'])} letters, "
          f"{sum(layer['counts'].values())} holds from "
          f"{len(calibration)} session(s)")
    print(f"map        : {layer['corrections']}")
    print(f"other signer (dataset hold-out): checked by evaluate_personal.py, not here\n")

    for path in checks:
        payload = load(path)
        holds = [hold for hold in read_holds([payload]) if hold["label"] in classes]
        if not holds:
            print(f"{path.name}: no letter holds, skipped")
            continue

        rows = [row for row in personal.read_samples([payload]) if row["label"] in classes]
        base_probs = [forward(model, row["vector"]) for row in rows]
        base_hit = personal_hit = 0
        for row, base in zip(rows, base_probs):
            corrected = personal.apply(classes, base, layer, row["vector"])
            base_hit += classes[max(range(len(base)), key=base.__getitem__)] == row["label"]
            personal_hit += (
                classes[max(range(len(corrected)), key=corrected.__getitem__)] == row["label"]
            )

        typed = typed_score(model, classes, holds, layer)
        print(f"{path.name}  {len(holds)} holds")
        shared = calibration_ids & {
            sample.get("id")
            for sample in payload.get("samples", [])
            if sample.get("id")
        }
        if shared:
            print(f"  WARNING: {len(shared)} hold(s) here are also in the calibration "
                  f"session, so this score is leaky")
        print(f"  hold-averaged: {base_hit}/{len(rows)} -> {personal_hit}/{len(rows)}  "
              f"({personal_hit - base_hit:+d})")
        print(f"  typed        : {typed['base']['correct']}/{typed['holds']} -> "
              f"{typed['personal']['correct']}/{typed['holds']}  "
              f"(wrong {typed['base']['wrong']} -> {typed['personal']['wrong']}, "
              f"nothing {typed['base']['nothing']} -> {typed['personal']['nothing']})")
        if typed["personal"]["wrong_readings"]:
            pairs = ", ".join(
                f"{item['truth']}->{item['typed']} x{item['count']}"
                for item in typed["personal"]["wrong_readings"][:8]
            )
            print(f"  still wrong  : {pairs}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--list", action="store_true", help="show saved sessions")
    parser.add_argument("--report", nargs="*", type=Path, default=[],
                        help="explain these saved sessions hold by hold")
    parser.add_argument("--layer", action="store_true",
                        help="fit from calibration sessions and score each check session")
    parser.add_argument("--calibration", nargs="*", default=[],
                        help="extra calibration files for --report / --layer")
    args = parser.parse_args()

    if args.list:
        list_sessions()
    if args.report:
        report(args.report, calibration_files(args.calibration))
    if args.layer:
        layer_report(args.calibration)
    if not (args.list or args.report or args.layer):
        parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
