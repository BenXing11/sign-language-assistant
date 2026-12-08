"""Check that the exported weights compute the same thing in JS as in Python.

    python scripts/test_model_parity.py

The training report is produced with PyTorch. The app uses web/js/mlp.js. If
those two disagree - wrong ReLU placement, transposed weights, a missing
softmax - every number in the report becomes fiction. This compares them on
real landmark vectors and fails loudly on any drift.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from mlp_model import forward as mlp_model_forward  # noqa: E402

MODEL = ROOT / "web" / "models" / "letters_mlp.json"
DATA = ROOT / "data" / "landmarks" / "letters.npz"

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
const { loadMlp, predictMlp } = await import(process.argv[3]);
const payload = JSON.parse(readFileSync(process.argv[2], "utf8"));
// loadMlp fetches; build the same structure from disk so this stays offline.
const model = JSON.parse(readFileSync(payload.model, "utf8"));
for (const block of model.weights) {
  block.weight = block.weight.map((row) => Float32Array.from(row));
  block.bias = Float32Array.from(block.bias);
}
const out = payload.vectors.map((v) => Array.from(predictMlp(model, v)));
console.log(JSON.stringify(out));
"""


def python_forward(model: dict, vector: list[float]) -> list[float]:
    """Deliberately a separate implementation from torch, using the JSON only."""
    activation = np.asarray(vector, dtype=np.float64)
    blocks = model["weights"]
    for index, block in enumerate(blocks):
        weight = np.asarray(block["weight"], dtype=np.float64)
        bias = np.asarray(block["bias"], dtype=np.float64)
        activation = weight @ activation + bias
        if index < len(blocks) - 1:
            activation = np.maximum(0.0, activation)
    shifted = np.exp(activation - activation.max())
    return (shifted / shifted.sum()).tolist()


def main() -> int:
    if not MODEL.exists():
        print(f"missing {MODEL}; run scripts/train_letters.py first")
        return 1

    model = json.loads(MODEL.read_text(encoding="utf-8"))
    labels = model["classes"]

    rng = np.random.default_rng(7)
    if DATA.exists():
        bundle = np.load(DATA, allow_pickle=True)
        X = bundle["X"]
        picks = rng.choice(len(X), size=min(80, len(X)), replace=False)
        vectors = X[picks].astype(np.float64).tolist()
        source = f"{len(vectors)} real landmark vectors from {DATA.name}"
    else:
        vectors = rng.normal(size=(80, model["input"])).tolist()
        source = "80 random vectors (landmark file not found)"

    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as handle:
        handle.write(NODE_SCRIPT)
        script_path = handle.name

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump({"model": str(MODEL), "vectors": vectors}, handle)
        payload_path = handle.name

    result = subprocess.run(
        ["node", script_path, payload_path, (ROOT / "web" / "js" / "mlp.js").as_uri()],
        cwd=ROOT, capture_output=True, text=True, timeout=120,
    )
    Path(script_path).unlink(missing_ok=True)
    Path(payload_path).unlink(missing_ok=True)

    if result.returncode != 0:
        print("node failed:\n" + result.stderr)
        return 1

    js_output = json.loads(result.stdout)
    worst = 0.0
    worst_script = 0.0
    argmax_mismatches = 0
    for vector, js_probs in zip(vectors, js_output):
        py_probs = python_forward(model, vector)
        script_probs = mlp_model_forward(model, vector)
        worst = max(worst, max(abs(a - b) for a, b in zip(py_probs, js_probs)))
        worst_script = max(worst_script, max(abs(a - b) for a, b in zip(py_probs, script_probs)))
        if int(np.argmax(py_probs)) != int(np.argmax(js_probs)):
            argmax_mismatches += 1

    print(f"model       : {MODEL.name} ({len(labels)} classes)")
    print(f"inputs      : {source}")
    print(f"max difference JS vs numpy reference : {worst:.3e}")
    print(f"max difference scripts/mlp_model.py  : {worst_script:.3e}")
    print(f"argmax drift: {argmax_mismatches}")

    if argmax_mismatches or worst > 1e-4 or worst_script > 1e-9:
        print("FAIL: the browser forward pass disagrees with the training code.")
        return 1

    print("PASS: exported weights reproduce the same predictions in JS.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
