"""Turn the ASL Alphabet images into normalised hand-landmark vectors.

    python scripts/extract_letters.py [--per-class 400] [--resume]

843 images per class is what the dataset has; a few hundred is plenty for an
MLP of this size and keeps the run to minutes. Frames where MediaPipe finds no
hand are dropped, never guessed at - the count is reported per class.

The output is rewritten after every class and `--resume` continues from it, so
an interrupted run (or a machine restart) costs one class, not the whole pass.

Output: data/landmarks/letters.npz  (X: float32 [N,63], y: int32 [N], labels)
        eval/letters_extract.json   (how many were kept and dropped, per class)
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from normalize import NORMALIZER, normalize_landmarks  # noqa: E402

from app.config import UNSUPPORTED_LETTERS  # noqa: E402

RAW = ROOT / "data" / "raw" / "asl-alphabet"
DEST = ROOT / "data" / "landmarks" / "letters.npz"
REPORT = ROOT / "eval" / "letters_extract.json"

MODEL_CANDIDATES = [
    ROOT / "web" / "vendor" / "hand_landmarker.task",
    ROOT / "data" / "models" / "hand_landmarker.task",
]
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# Dataset folders that are not letters of the alphabet.
#
# "space" and "del" are real static signs, so they stay as control classes.
# "nothing" is excluded on purpose: those images are empty scenes with no hand,
# and this pipeline drops frames where no hand is detected. Keeping the class
# would teach the model "nothing = whatever hand shape survived detection",
# which is the opposite of what it means. The app gets that state for free:
# no detected hand, nothing committed.
CONTROL_FOLDERS = {"space", "del"}
EXCLUDED_FOLDERS = {"nothing"}


def find_model() -> Path:
    for candidate in MODEL_CANDIDATES:
        if candidate.exists() and candidate.stat().st_size > 1_000_000:
            return candidate
    target = ROOT / "data" / "models" / "hand_landmarker.task"
    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading hand model to {target} ...")
    with urllib.request.urlopen(MODEL_URL, timeout=120) as response:
        target.write_bytes(response.read())
    return target


def find_train_dir() -> Path:
    """The archive nests asl_alphabet_train twice; find the folder holding A/."""
    if not RAW.exists():
        raise SystemExit(f"{RAW} is missing. Run: python scripts/fetch_datasets.py letters")
    for candidate in RAW.rglob("A"):
        if candidate.is_dir() and any(candidate.glob("*.jpg")):
            return candidate.parent
    raise SystemExit(f"No class folders with .jpg files under {RAW}")


def write_outputs(features: dict[str, list[list[float]]], wanted: list[str],
                  report: dict[str, dict[str, int]], skipped: list[str]) -> None:
    """Save what exists so far, in `wanted` order, with stable class indices."""
    X_list: list[list[float]] = []
    y_list: list[int] = []
    for index, folder in enumerate(wanted):
        rows = features.get(folder, [])
        X_list.extend(rows)
        y_list.extend([index] * len(rows))

    X = np.asarray(X_list, dtype=np.float32).reshape(-1, 63)
    y = np.asarray(y_list, dtype=np.int32)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEST, X=X, y=y, labels=np.array(wanted), normalizer=np.array(NORMALIZER))

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(
        json.dumps(
            {
                "per_class": {folder: report[folder] for folder in wanted if folder in report},
                "total": int(len(X)),
                "classes": wanted,
                "skipped_classes": skipped,
                "normalizer": NORMALIZER,
                "landmarker": "hand_landmarker.task float16, IMAGE mode, num_hands=1",
                "source": "kaggle grassknoted/asl-alphabet",
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def load_progress(wanted: list[str], per_class: int) -> tuple[dict[str, list[list[float]]], dict]:
    """Recover finished classes from the previous run, if any."""
    empty: dict[str, list[list[float]]] = {}
    if not (DEST.exists() and REPORT.exists()):
        return empty, {}

    try:
        bundle = np.load(DEST, allow_pickle=True)
        previous = json.loads(REPORT.read_text(encoding="utf-8"))
    except Exception as error:  # corrupt or half-written: start clean
        print(f"could not resume ({error}); starting from scratch")
        return empty, {}

    if "normalizer" in bundle and str(bundle["normalizer"]) != NORMALIZER:
        print("previous run used a different normalizer; starting from scratch")
        return empty, {}

    previous_labels = [str(label) for label in bundle["labels"]]
    X = bundle["X"]
    y = bundle["y"]
    features: dict[str, list[list[float]]] = {}
    report: dict[str, dict[str, int]] = {}

    for name, info in previous.get("per_class", {}).items():
        if name not in wanted or info.get("attempted") != per_class:
            continue
        if name not in previous_labels:
            continue
        index = previous_labels.index(name)
        features[name] = X[y == index].tolist()
        report[name] = info

    return features, report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-class", type=int, default=400)
    parser.add_argument("--seed", type=int, default=20261208)
    parser.add_argument("--resume", action="store_true", help="keep classes finished by a previous run")
    args = parser.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision

    model_path = find_model()
    train_dir = find_train_dir()
    print(f"images : {train_dir}")
    print(f"model  : {model_path}")

    folders = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    wanted = [f for f in folders if f not in UNSUPPORTED_LETTERS and f not in EXCLUDED_FOLDERS]
    skipped = [f for f in folders if f in UNSUPPORTED_LETTERS]
    excluded = [f for f in folders if f in EXCLUDED_FOLDERS]
    print(f"classes: {len(wanted)} kept, skipped {skipped} (need motion), excluded {excluded} (no hand in frame)")

    features: dict[str, list[list[float]]] = {}
    report: dict[str, dict[str, int]] = {}
    if args.resume:
        features, report = load_progress(wanted, args.per_class)
        if features:
            print(f"resuming: {len(features)} classes already done "
                  f"({sum(len(v) for v in features.values())} samples)")

    options = vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        running_mode=vision.RunningMode.IMAGE,
        num_hands=1,
        min_hand_detection_confidence=0.3,
    )

    rng = random.Random(args.seed)

    with vision.HandLandmarker.create_from_options(options) as landmarker:
        for folder in wanted:
            if folder in features:
                print(f"  {folder:<8} already done")
                continue

            images = sorted((train_dir / folder).glob("*.jpg"))
            rng.shuffle(images)
            images = images[: args.per_class]

            rows: list[list[float]] = []
            dropped = 0
            for index, path in enumerate(images, start=1):
                try:
                    image = mp.Image.create_from_file(str(path))
                except Exception:
                    dropped += 1
                    continue

                result = landmarker.detect(image)
                if not result.hand_landmarks:
                    dropped += 1
                    continue

                points = [[p.x, p.y, p.z] for p in result.hand_landmarks[0]]
                vector = normalize_landmarks(points)
                if vector is None:
                    dropped += 1
                    continue

                rows.append(vector)
                if index % 100 == 0:
                    print(f"\r  {folder:<8} {index}/{len(images)}  kept {len(rows)}  "
                          f"dropped {dropped}", end="", flush=True)

            features[folder] = rows
            report[folder] = {"kept": len(rows), "dropped": dropped, "attempted": len(images)}
            print(f"\r  {folder:<8} kept {len(rows):<4} dropped {dropped:<4} "
                  f"({len(rows) / max(1, len(images)) * 100:.0f}% usable)")

            # Save after each class so an interruption cannot cost the whole run.
            write_outputs(features, wanted, report, skipped)

    write_outputs(features, wanted, report, skipped)

    total = sum(len(v) for v in features.values())
    print(f"\nwrote {DEST}  X=({total}, 63)  classes={len(wanted)}")
    print(f"wrote {REPORT}")


if __name__ == "__main__":
    main()
