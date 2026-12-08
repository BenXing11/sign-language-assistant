"""Train the static fingerspelling classifier and export it for the browser.

    python scripts/train_letters.py

Reads data/landmarks/letters.npz, trains a small MLP, writes:
    web/models/letters_mlp.json          weights for the browser forward pass
    eval/letters_report.json             accuracy, per-class, confusions
    eval/letters_confusion.png           confusion matrix image

The honest framing: the ASL Alphabet dataset is one signer on a clean
background. A random hold-out from that dataset measures "can it memorise this
signer", not "does it work for you". The webcam numbers come later, from your
own recordings, and are reported separately.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "landmarks" / "letters.npz"
EVAL = ROOT / "eval"
MODEL_JSON = ROOT / "web" / "models" / "letters_mlp.json"

FEATURES = 63


class MLP(nn.Module):
    def __init__(self, n_features: int, n_classes: int, hidden: tuple[int, int] = (128, 64)):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(n_features, hidden[0]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden[0], hidden[1]),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(hidden[1], n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


# ------------------------------------------------------------------ augmentation


def rotate_xy(vectors: np.ndarray, degrees: np.ndarray) -> np.ndarray:
    """Rotate each hand in the image plane, around the wrist (already the origin).

    Small angles only. Wide rotation would erase the difference between letter
    pairs that differ by orientation (G/Q, H/U), which is the reason the
    normaliser deliberately does not de-rotate.
    """
    radians = np.deg2rad(degrees)
    cos = np.cos(radians)[:, None]
    sin = np.sin(radians)[:, None]
    points = vectors.reshape(-1, 21, 3).copy()
    x = points[:, :, 0].copy()
    y = points[:, :, 1].copy()
    points[:, :, 0] = x * cos - y * sin
    points[:, :, 1] = x * sin + y * cos
    return points.reshape(-1, FEATURES).astype(np.float32)


def mirror(vectors: np.ndarray) -> np.ndarray:
    """Flip x, which is what a left hand looks like after wrist-translation.

    This is how left-handed users are covered: the dataset is right-handed, and
    mirroring during training is better than guessing handedness at capture.
    """
    out = vectors.reshape(-1, 21, 3).copy()
    out[:, :, 0] *= -1
    return out.reshape(-1, FEATURES).astype(np.float32)


def augment(X: np.ndarray, y: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    angles = rng.uniform(-10, 10, size=len(X))
    variants_x = [X, mirror(X), rotate_xy(X, angles)]
    variants_y = [y, y, y]
    return np.concatenate(variants_x), np.concatenate(variants_y)


# ------------------------------------------------------------------------- data


def split(n: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    n_test = int(n * 0.15)
    n_val = int(n * 0.15)
    return order[n_test + n_val:], order[n_test:n_test + n_val], order[:n_test]


def accuracy(model: MLP, X: np.ndarray, y: np.ndarray) -> tuple[float, np.ndarray]:
    model.eval()
    with torch.no_grad():
        logits = model(torch.from_numpy(X))
        predictions = logits.argmax(dim=1).numpy()
    return float((predictions == y).mean()), predictions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261208)
    args = parser.parse_args()

    if not DATA.exists():
        raise SystemExit(f"{DATA} is missing. Run: python scripts/extract_letters.py")

    bundle = np.load(DATA, allow_pickle=True)
    X = bundle["X"].astype(np.float32)
    y = bundle["y"].astype(np.int64)
    labels = [str(label) for label in bundle["labels"]]
    normalizer = str(bundle["normalizer"])

    print(f"loaded {X.shape[0]} samples, {len(labels)} classes, normalizer {normalizer}")
    print("classes:", " ".join(labels))

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    train_idx, val_idx, test_idx = split(len(X), args.seed)
    X_train, y_train = augment(X[train_idx], y[train_idx], args.seed)

    # Shuffle the augmented set so the mirrored copies are not all contiguous.
    order = rng.permutation(len(X_train))
    X_train, y_train = X_train[order], y_train[order]

    print(f"train {len(train_idx)} -> {len(X_train)} after augmentation, "
          f"val {len(val_idx)}, test {len(test_idx)}")

    model = MLP(FEATURES, len(labels))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    X_val = torch.from_numpy(X[val_idx])
    y_val = torch.from_numpy(y[val_idx])
    y_test = y[test_idx]

    batch_size = 128
    best_val = 0.0
    best_state = None
    history = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        order = rng.permutation(len(X_train))
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            batch = order[start:start + batch_size]
            xb = torch.from_numpy(X_train[batch])
            yb = torch.from_numpy(y_train[batch])
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)

        val_accuracy, _ = accuracy(model, X_val.numpy(), y_val.numpy())
        history.append({"epoch": epoch, "train_loss": total_loss / len(X_train), "val": val_accuracy})
        if val_accuracy > best_val:
            best_val = val_accuracy
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch % 10 == 0 or epoch == 1:
            print(f"  epoch {epoch:3d}  loss {total_loss / len(X_train):.4f}  val {val_accuracy:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    train_accuracy, _ = accuracy(model, X[train_idx], y[train_idx])
    val_accuracy, _ = accuracy(model, X[val_idx], y[val_idx])
    test_accuracy, test_predictions = accuracy(model, X[test_idx], y_test)

    # Mirror stress test: a left hand, which the dataset does not contain.
    mirrored_accuracy, _ = accuracy(model, mirror(X[test_idx]), y_test)

    n_classes = len(labels)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    for truth, predicted in zip(y_test, test_predictions):
        confusion[truth, predicted] += 1

    per_class = {}
    for index, label in enumerate(labels):
        support = int(confusion[index].sum())
        correct = int(confusion[index, index])
        per_class[label] = {
            "support": support,
            "correct": correct,
            "accuracy": round(correct / support, 4) if support else None,
        }

    confusions = []
    for truth in range(n_classes):
        for predicted in range(n_classes):
            if truth != predicted and confusion[truth, predicted] > 0:
                confusions.append({
                    "truth": labels[truth],
                    "predicted_as": labels[predicted],
                    "count": int(confusion[truth, predicted]),
                })
    confusions.sort(key=lambda item: -item["count"])

    EVAL.mkdir(parents=True, exist_ok=True)
    report = {
        "dataset": "kaggle grassknoted/asl-alphabet (landmarks only)",
        "samples": int(len(X)),
        "classes": labels,
        "split": {
            "train": int(len(train_idx)),
            "val": int(len(val_idx)),
            "test": int(len(test_idx)),
            "method": "random split within one signer; consecutive frames are near-duplicates",
        },
        "accuracy": {
            "train": round(train_accuracy, 4),
            "val": round(val_accuracy, 4),
            "test": round(test_accuracy, 4),
            "test_mirrored_left_hand": round(mirrored_accuracy, 4),
        },
        "per_class": per_class,
        "top_confusions": confusions[:20],
        "confusion_matrix": confusion.tolist(),
        "normalizer": normalizer,
        "caveat": (
            "One signer, clean background, controlled framing, and consecutive frames in the "
            "dataset are near-duplicates, so this is an optimistic upper bound: it measures how "
            "well the model memorises that signer, not how well it reads the project owner's "
            "hand. Webcam numbers are reported separately and are the ones that matter."
        ),
        "history": history,
    }
    (EVAL / "letters_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=(13, 11))
    image = axes.imshow(confusion, cmap="Blues")
    axes.set_xticks(range(n_classes), labels, rotation=90)
    axes.set_yticks(range(n_classes), labels)
    axes.set_xlabel("predicted")
    axes.set_ylabel("true")
    axes.set_title(f"ASL Alphabet hold-out (same signer) - accuracy {test_accuracy:.1%}")
    for row in range(n_classes):
        for column in range(n_classes):
            count = confusion[row, column]
            if count:
                axes.text(column, row, str(count), ha="center", va="center",
                          fontsize=6, color="white" if count > confusion.max() / 2 else "black")
    figure.colorbar(image, ax=axes, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(EVAL / "letters_confusion.png", dpi=140)
    plt.close(figure)

    # ---------------------------------------------------------------- export
    MODEL_JSON.parent.mkdir(parents=True, exist_ok=True)
    weights = []
    for layer in model.layers:
        if isinstance(layer, nn.Linear):
            weights.append({
                "weight": np.round(layer.weight.detach().numpy(), 6).tolist(),
                "bias": np.round(layer.bias.detach().numpy(), 6).tolist(),
            })

    MODEL_JSON.write_text(json.dumps({
        "name": "letters-mlp",
        "version": 1,
        "input": FEATURES,
        "classes": labels,
        "normalizer": normalizer,
        "activation": "relu",
        "output": "softmax over logits",
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "weights": weights,
        "trained_on": "asl-alphabet landmarks, single signer",
        "accuracy": {"test": round(test_accuracy, 4), "test_mirrored": round(mirrored_accuracy, 4)},
    }), encoding="utf-8")

    print()
    print(f"train {train_accuracy:.3f} | val {val_accuracy:.3f} | test {test_accuracy:.3f} "
          f"| mirrored {mirrored_accuracy:.3f}")
    weakest = sorted(per_class.items(), key=lambda item: (item[1]["accuracy"] or 0))[:5]
    print("weakest classes:", ", ".join(f"{k} {v['accuracy']:.2f}" for k, v in weakest))
    print(f"wrote {MODEL_JSON} ({MODEL_JSON.stat().st_size / 1e3:.0f} kB)")
    print(f"wrote {EVAL / 'letters_report.json'}")
    print(f"wrote {EVAL / 'letters_confusion.png'}")


if __name__ == "__main__":
    main()
