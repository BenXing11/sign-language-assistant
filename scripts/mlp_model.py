"""A dependency-free forward pass over the exported MLP JSON.

The browser runs web/js/mlp.js; the scripts run this. Both read the same file,
so the exported model is the only definition of what the app predicts.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "web" / "models" / "letters_mlp.json"


def load_model(path: Path = MODEL_PATH) -> dict:
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run: python scripts/train_letters.py")
    return json.loads(path.read_text(encoding="utf-8"))


def forward(model: dict, vector: Sequence[float]) -> list[float]:
    """Return softmax probabilities, one per class."""
    activation = [float(value) for value in vector]
    blocks = model["weights"]

    for index, block in enumerate(blocks):
        weight = block["weight"]
        bias = block["bias"]
        is_last = index == len(blocks) - 1
        output = []
        for row, offset in zip(weight, bias):
            total = offset
            for w, x in zip(row, activation):
                total += w * x
            output.append(total if is_last else max(0.0, total))
        activation = output

    top = max(activation)
    exps = [math.exp(value - top) for value in activation]
    total = sum(exps)
    return [value / total for value in exps]


def predict(model: dict, vector: Sequence[float]) -> tuple[str, float]:
    probabilities = forward(model, vector)
    index = max(range(len(probabilities)), key=probabilities.__getitem__)
    return model["classes"][index], probabilities[index]
