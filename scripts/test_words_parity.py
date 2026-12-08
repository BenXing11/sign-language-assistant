"""Check the browser's word-sign CNN against PyTorch's own outputs.

    python scripts/train_words.py     # writes eval/words_probe.json
    python scripts/test_words_parity.py

train_words.py records three real test sequences and the probabilities PyTorch
produced for them. This runs web/js/words.js on the same numbers and compares.
Any drift means the app is running a different network from the one that was
evaluated, which would make the report worthless.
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

MODEL = ROOT / "web" / "models" / "words_cnn.json"
PROBE = ROOT / "eval" / "words_probe.json"

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
const { predictWords } = await import(process.argv[3]);
const payload = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out = payload.inputs.map((channels) => {
  // Channels-first [63][32] -> frames-first [32][63], which is what the app has.
  const frames = [];
  for (let t = 0; t < channels[0].length; t += 1) {
    const frame = new Array(channels.length);
    for (let f = 0; f < channels.length; f += 1) frame[f] = channels[f][t];
    frames.push(frame);
  }
  return Array.from(predictWords(payload.model, frames));
});
console.log(JSON.stringify(out));
"""


def main() -> int:
    if not MODEL.exists() or not PROBE.exists():
        print("missing model or probe; run scripts/train_words.py first")
        return 1

    model = json.loads(MODEL.read_text(encoding="utf-8"))
    probe = json.loads(PROBE.read_text(encoding="utf-8"))

    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as handle:
        handle.write(NODE_SCRIPT)
        script_path = handle.name

    payload = {"model": model, "inputs": probe["inputs"]}
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(payload, handle)
        payload_path = handle.name

    result = subprocess.run(
        ["node", script_path, payload_path, (ROOT / "web" / "js" / "words.js").as_uri()],
        cwd=ROOT, capture_output=True, text=True, timeout=180,
    )
    Path(script_path).unlink(missing_ok=True)
    Path(payload_path).unlink(missing_ok=True)

    if result.returncode != 0:
        print("node failed:\n" + result.stderr)
        return 1

    got = json.loads(result.stdout)
    expected = np.asarray(probe["expected"], dtype=np.float64)
    worst = 0.0
    drift = 0
    for js_probs, torch_probs in zip(got, expected):
        worst = max(worst, float(np.max(np.abs(np.asarray(js_probs) - torch_probs))))
        if int(np.argmax(js_probs)) != int(np.argmax(torch_probs)):
            drift += 1

    print(f"sequences compared : {len(got)}")
    print(f"max difference     : {worst:.3e}")
    print(f"argmax drift       : {drift}")
    print(f"truth              : {', '.join(probe['truth'])}")

    if drift or worst > 1e-4:
        print("FAIL: the browser runs a different network from the one evaluated.")
        return 1

    print("PASS: the browser reproduces the trained network.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
