"""Train the word-sign classifier and export it for the browser.

    python scripts/train_words.py

Reads data/landmarks/words.npz, trains a small 1D CNN over 32 frames of 63
landmark numbers, and writes:
    web/models/words_cnn.json   declarative layers the browser can run
    eval/words_report.json      accuracy, per-sign, confusions
    eval/words_probe.json       the torch outputs that the JS is checked against

The split is by participant, so no person appears in both training and test.
That is what makes this number worth more than the letters one: it is a
different-signer result, not a different-frame result.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

DATA = ROOT / "data" / "landmarks" / "words.npz"
EVAL = ROOT / "eval"
MODEL_JSON = ROOT / "web" / "models" / "words_cnn.json"
PROBE = EVAL / "words_probe.json"


class WordNet(nn.Module):
    """Small temporal CNN. Channels-first: [batch, 63 features, 32 frames]."""

    def __init__(self, features: int, classes: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(features, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(48, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
        )
        # 32 frames -> 16 -> 8. The third conv does not pool: dropping to four
        # frames throws away the movement that makes a sign a sign.
        self.frames_after = 8
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(64 * self.frames_after, classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.body(x))


def augment(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Mirror, shift in time, and jitter. No time reversal: that is a different sign."""
    rng = np.random.default_rng(seed)

    mirrored = X.copy()
    mirrored[:, :, 0::3] *= -1.0

    shifted = X.copy()
    for i in range(len(shifted)):
        step = int(rng.integers(-3, 4))
        if step:
            shifted[i] = np.roll(shifted[i], step, axis=0)
            if step > 0:
                shifted[i, :step] = shifted[i, step]
            else:
                shifted[i, step:] = shifted[i, step - 1]

    jittered = X + rng.normal(0.0, 0.01, size=X.shape).astype(np.float32)

    return (
        np.concatenate([X, mirrored, shifted, jittered]).astype(np.float32),
        np.concatenate([y, y, y, y]),
    )


def split_by_participant(people: np.ndarray, seed: int) -> dict[str, np.ndarray]:
    """Three held-out signers for test, three for validation, the rest for training."""
    unique = np.array(sorted(set(people.tolist())))
    rng = np.random.default_rng(seed)
    rng.shuffle(unique)
    test, val, train = unique[:3], unique[3:6], unique[6:]
    return {
        "train": np.isin(people, train),
        "val": np.isin(people, val),
        "test": np.isin(people, test),
    }


def score(model: WordNet, X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        predictions = logits.argmax(dim=1).numpy()
    return float((predictions == y).mean()), predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    if not DATA.exists():
        raise SystemExit(f"{DATA} is missing. Run: python scripts/extract_words.py")

    bundle = np.load(DATA, allow_pickle=True)
    X = bundle["X"].astype(np.float32)
    y = bundle["y"].astype(np.int64)
    people = bundle["participants"]
    labels = [str(label) for label in bundle["labels"]]
    normalizer = str(bundle["normalizer"])
    frames = int(bundle["frames"])

    print(f"loaded {X.shape[0]} sequences, {len(labels)} signs, "
          f"{len(set(people.tolist()))} signers, {frames} frames each")
    print("signs:", " ".join(labels))

    masks = split_by_participant(people, args.seed)
    for name, mask in masks.items():
        counts = Counter(y[mask].tolist())
        print(f"  {name:<5} {int(mask.sum()):>5} sequences from "
              f"{len(set(people[mask].tolist()))} signers; "
              f"min per sign {min(counts.get(i, 0) for i in range(len(labels)))}")

    X_train, y_train = augment(X[masks["train"]], y[masks["train"]], args.seed)
    order = np.random.default_rng(args.seed).permutation(len(X_train))
    X_train, y_train = X_train[order], y_train[order]

    torch.manual_seed(args.seed)
    model = WordNet(X.shape[2], len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

    def as_batch(array: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.transpose(array, (0, 2, 1)).copy())

    X_val, y_val = as_batch(X[masks["val"]]), y[masks["val"]]
    X_test, y_test = as_batch(X[masks["test"]]), y[masks["test"]]

    best_val, best_state, history = 0.0, None, []
    batch_size = 64

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = np.random.default_rng(args.seed + epoch).permutation(len(X_train))
        total = 0.0
        for start in range(0, len(order), batch_size):
            index = order[start:start + batch_size]
            batch_x = as_batch(X_train[index])
            batch_y = torch.from_numpy(y_train[index])
            optimizer.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(index)

        model.eval()
        with torch.no_grad():
            val_accuracy = float((model(X_val).argmax(dim=1) == y_val).float().mean())
        history.append({"epoch": epoch, "train_loss": total / len(X_train), "val": val_accuracy})
        if val_accuracy > best_val:
            best_val = val_accuracy
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  loss {total / len(X_train):.4f}  val {val_accuracy:.4f}")

    if best_state:
        model.load_state_dict(best_state)

    train_accuracy, _ = score(model, as_batch(X[masks["train"]]), y[masks["train"]])
    val_accuracy, _ = score(model, X_val, y[masks["val"]])
    test_accuracy, prediction = score(model, X_test, y[masks["test"]])

    n = len(labels)
    confusion = np.zeros((n, n), dtype=int)
    for truth, guessed in zip(y[masks["test"]], prediction):
        confusion[truth, guessed] += 1

    per_sign = {
        label: {
            "support": int(confusion[i].sum()),
            "correct": int(confusion[i, i]),
            "accuracy": round(float(confusion[i, i] / max(1, confusion[i].sum())), 4),
        }
        for i, label in enumerate(labels)
    }
    confusions = sorted(
        (
            {"truth": labels[t], "predicted_as": labels[p], "count": int(confusion[t, p])}
            for t in range(n)
            for p in range(n)
            if t != p and confusion[t, p]
        ),
        key=lambda item: -item["count"],
    )

    held_out = sorted(set(people[masks["test"]].tolist()))

    EVAL.mkdir(parents=True, exist_ok=True)
    (EVAL / "words_report.json").write_text(json.dumps({
        "source": "kaggle asl-signs, hand landmarks only",
        "sequences": int(len(X)),
        "signs": labels,
        "split": {
            "method": "by participant: no signer appears in two splits",
            "train": int(masks["train"].sum()),
            "val": int(masks["val"].sum()),
            "test": int(masks["test"].sum()),
            "held_out_participants": held_out,
        },
        "accuracy": {
            "train": round(train_accuracy, 4),
            "val": round(val_accuracy, 4),
            "test": round(test_accuracy, 4),
            "chance": round(1 / len(labels), 4),
        },
        "per_sign": per_sign,
        "top_confusions": confusions[:12],
        "confusion_matrix": confusion.tolist(),
        "normalizer": normalizer,
        "caveat": (
            "Unseen signers from the same dataset, same studio setup, and only "
            f"{len(labels)} signs. This is a much stricter test than the letters hold-out, but it "
            "is still not your camera: the app's own webcam result is reported separately."
        ),
        "history": history,
    }, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- export
    def tensor_values(tensor: torch.Tensor) -> list:
        return np.round(tensor.detach().numpy(), 6).tolist()

    layers: list[dict] = []
    for layer in model.body:
        if isinstance(layer, nn.Conv1d):
            layers.append({
                "type": "conv1d",
                "in": layer.in_channels,
                "out": layer.out_channels,
                "kernel": layer.kernel_size[0],
                "pad": layer.padding[0],
                "weight": tensor_values(layer.weight),
                "bias": tensor_values(layer.bias),
            })
        elif isinstance(layer, nn.ReLU):
            layers.append({"type": "relu"})
        elif isinstance(layer, nn.MaxPool1d):
            layers.append({"type": "maxpool", "size": 2})

    linear = next(layer for layer in model.head if isinstance(layer, nn.Linear))
    layers.append({"type": "flatten"})
    layers.append({
        "type": "linear",
        "in": linear.in_features,
        "out": linear.out_features,
        "weight": tensor_values(linear.weight),
        "bias": tensor_values(linear.bias),
    })

    MODEL_JSON.parent.mkdir(parents=True, exist_ok=True)
    MODEL_JSON.write_text(json.dumps({
        "name": "words-cnn",
        "version": 1,
        "frames": frames,
        "features": X.shape[2],
        "classes": labels,
        "normalizer": normalizer,
        "order": "channels first: [features, frames]",
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "layers": layers,
        "trained_on": "asl-signs, 21 signers, hand landmarks only",
        "accuracy": {"test": round(test_accuracy, 4), "val": round(val_accuracy, 4)},
    }), encoding="utf-8")

    # Probes: the exact torch outputs the browser code must reproduce.
    picks = np.random.default_rng(11).choice(int(masks["test"].sum()), size=3, replace=False)
    probe_inputs = X_test.numpy()[picks]
    with torch.no_grad():
        probe_outputs = torch.softmax(model(torch.from_numpy(probe_inputs)), dim=1).numpy()
    PROBE.write_text(json.dumps({
        "model": "words-cnn v1",
        "note": "channels-first inputs [3, 63, 32] and torch softmax outputs",
        "inputs": np.round(probe_inputs, 6).tolist(),
        "expected": np.round(probe_outputs, 6).tolist(),
        "truth": [labels[i] for i in y[masks["test"]][picks]],
    }), encoding="utf-8")

    print()
    print(f"train {train_accuracy:.3f} | val {val_accuracy:.3f} | test {test_accuracy:.3f} "
          f"| chance {1 / len(labels):.3f}")
    weakest = sorted(per_sign.items(), key=lambda item: item[1]["accuracy"])[:4]
    print("weakest signs:", ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in weakest))
    print(f"wrote {MODEL_JSON} ({MODEL_JSON.stat().st_size / 1e3:.0f} kB)")
    print(f"wrote {EVAL / 'words_report.json'}")
    print(f"wrote {PROBE}")


if __name__ == "__main__":
    main()
