"""Prove that scripts/normalize.py and web/js/normalize.js agree exactly.

    python scripts/test_normalize_parity.py

Generates landmark sets, normalises them in Python, then asks Node to run the
browser implementation on the same numbers. Any difference is a bug that would
silently cost accuracy in the app while the training report looked fine.
"""

from __future__ import annotations

import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

from normalize import FEATURE_COUNT, NORMALIZER, normalize_landmarks  # noqa: E402

NODE_SCRIPT = """
import { readFileSync } from "node:fs";
const { normalizeLandmarks, NORMALIZER } = await import(process.argv[3]);
const input = JSON.parse(readFileSync(process.argv[2], "utf8"));
const out = input.map((hand) => {
  const points = hand.map(([x, y, z]) => ({ x, y, z }));
  return normalizeLandmarks(points);
});
console.log(JSON.stringify({ normalizer: NORMALIZER, out }));
"""


def random_hand(rng: random.Random) -> list[list[float]]:
    """A plausible-ish hand: a wrist, a middle-finger base 0.1-0.3 away, and
    noise. Values stay in image space, sometimes with unrealistically large z."""
    wrist = (rng.random(), rng.random(), rng.uniform(-0.05, 0.05))
    spread = rng.uniform(0.08, 0.35)
    hand = []
    for index in range(21):
        if index == 0:
            hand.append([round(v, 6) for v in wrist])
            continue
        scale = spread if index == 9 else spread * rng.uniform(0.5, 1.8)
        hand.append([
            round(wrist[0] + rng.uniform(-1, 1) * scale, 6),
            round(wrist[1] + rng.uniform(-1, 1) * scale, 6),
            round(wrist[2] + rng.uniform(-1, 1) * scale * 0.4, 6),
        ])
    return hand


def main() -> int:
    rng = random.Random(20261208)
    hands = [random_hand(rng) for _ in range(250)]
    hands.append([[0.0, 0.0, 0.0]] * 21)                       # degenerate
    hands.append([[0.5, 0.5, 0.0]] * 20)                       # wrong length

    python_out = [normalize_landmarks(hand) for hand in hands]

    with tempfile.NamedTemporaryFile("w", suffix=".mjs", delete=False, encoding="utf-8") as handle:
        handle.write(NODE_SCRIPT)
        script_path = handle.name

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as handle:
        json.dump(hands, handle)
        payload_path = handle.name

    result = subprocess.run(
        ["node", script_path, payload_path, (ROOT / "web" / "js" / "normalize.js").as_uri()],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    Path(script_path).unlink(missing_ok=True)
    Path(payload_path).unlink(missing_ok=True)

    if result.returncode != 0:
        print("node failed:\n" + result.stderr)
        return 1

    js = json.loads(result.stdout)
    if js["normalizer"] != NORMALIZER:
        print(f"normalizer version mismatch: js={js['normalizer']} py={NORMALIZER}")
        return 1

    worst = 0.0
    mismatches = 0
    for index, (py_value, js_value) in enumerate(zip(python_out, js["out"])):
        if (py_value is None) != (js_value is None):
            print(f"null mismatch at hand {index}: python={py_value} js={js_value}")
            mismatches += 1
            continue
        if py_value is None:
            continue
        if len(py_value) != FEATURE_COUNT:
            print(f"hand {index}: python produced {len(py_value)} values")
            mismatches += 1
        for a, b in zip(py_value, js_value):
            worst = max(worst, abs(a - b))

    print(f"hands compared : {len(hands)}")
    print(f"finite vectors : {sum(1 for v in python_out if v is not None)}")
    print(f"nulls matched  : {sum(1 for v in python_out if v is None)} skipped as expected")
    print(f"largest difference: {worst:.3e}")

    if mismatches or worst != 0.0:
        print("FAIL: the two normalisers disagree.")
        return 1

    print("PASS: python and javascript normalisers are bit-identical.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
