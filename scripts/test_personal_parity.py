"""Check that the browser's personal layer matches the Python twin.

    python scripts/test_personal_parity.py
    python scripts/test_personal_parity.py data/sessions/<calibration>.json

The calibration maths decides which letter gets typed, so the browser and the
evaluation script must run the same numbers. This reads the same recordings in
both, fits the layer twice, and compares the fitted model and every output
probability.

Any real recording works as input; the default is whatever is in data/sessions/
or data/webcam/. With no recordings it falls back to a synthetic set, which still
catches a broken port even though it proves nothing about a real hand.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from mlp_model import load_model, forward  # noqa: E402
from normalize import NORMALIZER  # noqa: E402
import personal  # noqa: E402

SCHEMA = "slr-samples/1"

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
const { buildPersonalModel, applyPersonal, calibrationRows } = await import(process.argv[3]);
const { predictMlp, bestClass } = await import(process.argv[4]);
const payload = JSON.parse(readFileSync(process.argv[2], "utf8"));
const mlp = JSON.parse(readFileSync(payload.modelPath, "utf8"));
const predict = (vector) => bestClass(mlp, predictMlp(mlp, vector)).label;
const rows = calibrationRows(payload.payloads);
const model = buildPersonalModel(rows, predict);
const out = rows.map((row, i) => ({
  label: row.label,
  vector: row.vector,
  blended: applyPersonal(payload.classes, payload.base[i], model, row.vector),
}));
console.log(JSON.stringify({ rows, model, out }));
"""


def synthetic_payload() -> dict:
    """Two clearly separated shapes plus jitter, for a port check with no data."""
    samples = []
    for label, offset in (("N", 0.0), ("S", 1.0)):
        for hold in range(4):
            frames = []
            for frame in range(3):
                vector = []
                for index in range(63):
                    jitter = math.sin((index + 1) * (hold + 1) * (frame + 1) * 0.7) * 0.02
                    vector.append((offset if index % 3 == 1 else 0.0) + jitter + index * 0.001)
                frames.append(vector)
            samples.append({"label": label, "kind": "letter", "frames": frames})
    return {"schema": SCHEMA, "normalizer": NORMALIZER, "samples": samples}


def main() -> int:
    paths = [Path(arg) for arg in sys.argv[1:]]
    if not paths:
        paths = sorted((ROOT / "data" / "sessions").glob("*.json"))
        paths += sorted((ROOT / "data" / "webcam").glob("*.json"))

    payloads = []
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA:
            print(f"{path} has schema {payload.get('schema')!r}, expected {SCHEMA!r}")
            return 1
        if payload.get("normalizer") != NORMALIZER:
            print(f"{path} uses normalizer {payload.get('normalizer')!r}, expected {NORMALIZER!r}")
            return 1
        payload["_file"] = path.name
        payloads.append(payload)

    source = "recordings: " + ", ".join(path.name for path in paths) if payloads else "synthetic"
    if not payloads:
        payloads = [synthetic_payload()]

    rows = personal.read_samples(payloads)
    letters = load_model()
    classes = letters["classes"]

    def predict_base(vector):
        logits = forward(letters, vector)
        return classes[max(range(len(logits)), key=logits.__getitem__)]

    python_model = personal.build(
        [(row["label"], row["vector"]) for row in rows],
        predict_base=predict_base,
    )
    if python_model is None:
        print("not enough labelled samples to fit a personal layer")
        return 1

    base = [forward(letters, row["vector"]) for row in rows]

    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as handle:
        handle.write(NODE_SCRIPT)
        script_path = handle.name

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump({
            "payloads": payloads,
            "classes": classes,
            "base": base,
            "modelPath": str(ROOT / "web" / "models" / "letters_mlp.json"),
        }, handle)
        payload_path = handle.name

    result = subprocess.run(
        [
            "node", script_path, payload_path,
            (ROOT / "web" / "js" / "personal.js").as_uri(),
            (ROOT / "web" / "js" / "mlp.js").as_uri(),
        ],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    Path(script_path).unlink(missing_ok=True)
    Path(payload_path).unlink(missing_ok=True)

    if result.returncode != 0:
        print("node failed:\n" + result.stderr)
        return 1

    got = json.loads(result.stdout)
    js_model = got["model"]

    problems = []
    if js_model["classes"] != python_model["classes"]:
        problems.append(f"classes differ: {js_model['classes']} vs {python_model['classes']}")
    if js_model["corrections"] != python_model["corrections"]:
        problems.append(
            f"corrections differ: {js_model['corrections']} vs {python_model['corrections']}"
        )
    if js_model["gate"] != python_model["gate"]:
        problems.append(f"gate differs: {js_model['gate']} vs {python_model['gate']}")

    worst_rows = max(
        (abs(a - b) for js, py in zip(got["rows"], rows) for a, b in zip(js["vector"], py["vector"])),
        default=0.0,
    )

    worst_model = 0.0
    for key in ("mean", "scale"):
        for a, b in zip(js_model[key], python_model[key]):
            worst_model = max(worst_model, abs(a - b))
    for label in python_model["classes"]:
        for a, b in zip(js_model["centroids"][label], python_model["centroids"][label]):
            worst_model = max(worst_model, abs(a - b))
    worst_model = max(worst_model, abs(js_model["expected"] - python_model["expected"]))

    worst_probs = 0.0
    drift = 0
    for index, row in enumerate(rows):
        expected = personal.apply(classes, base[index], python_model, row["vector"])
        actual = got["out"][index]["blended"]
        worst_probs = max(worst_probs, max(abs(a - b) for a, b in zip(expected, actual)))
        if max(range(len(expected)), key=expected.__getitem__) != max(
            range(len(actual)), key=actual.__getitem__
        ):
            drift += 1

    print(f"source            : {source}")
    print(f"holds (rows)      : {len(rows)}")
    print(f"classes           : {', '.join(python_model['classes'])}")
    print(f"corrections       : {python_model['corrections']}")
    print(f"row difference    : {worst_rows:.3e}")
    print(f"model difference  : {worst_model:.3e}")
    print(f"probability diff  : {worst_probs:.3e}")
    print(f"argmax drift      : {drift}")
    for problem in problems:
        print("  " + problem)

    if problems or drift or max(worst_rows, worst_model, worst_probs) > 1e-6:
        print("FAIL: the browser runs different calibration maths from the report.")
        return 1

    print("PASS: the browser reproduces the documented personal layer.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
