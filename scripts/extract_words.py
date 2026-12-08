"""Turn asl-signs landmark sequences into normalised single-hand sequences.

    python scripts/extract_words.py

Each parquet file is one recording of one sign by one person, in long form:
one row per (frame, body part, landmark). Face and pose rows are discarded -
the app only ever has hand landmarks, and training on data the browser cannot
produce is how models end up useless at inference time.

The app watches one hand, so each sequence is reduced to one hand too: whichever
moved most. If that is the left hand it is mirrored, so a left-handed signer
looks right-handed to the model, exactly like the mirror augmentation used for
the letters.

Output: data/landmarks/words.npz  (X: float32 [N,32,63], y, participants, labels)
        eval/words_extract.json   (per sign: counts, frames, which hand signed)
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from normalize import FEATURE_COUNT, NORMALIZER, normalize_landmarks  # noqa: E402

from app.config import WORD_SIGNS  # noqa: E402

RAW = ROOT / "data" / "raw" / "asl-signs"
DEST = ROOT / "data" / "landmarks" / "words.npz"
REPORT = ROOT / "eval" / "words_extract.json"

FRAMES = 32
HAND_TYPES = ("left_hand", "right_hand")


def read_csv() -> list[dict]:
    import csv

    with (RAW / "train.csv").open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def hand_tracks(frame: pd.DataFrame, hand: str) -> dict[int, np.ndarray]:
    """{frame number: 21 x (x,y,z)} for one hand, dropping incomplete frames."""
    sub = frame[frame["type"] == hand]
    if sub.empty or len(sub) % 21:
        return {}
    sub = sub.sort_values(["frame", "landmark_index"])
    points = sub[["x", "y", "z"]].to_numpy(dtype=np.float32).reshape(-1, 21, 3)
    numbers = sub["frame"].to_numpy().reshape(-1, 21)[:, 0]
    return {int(number): points[i] for i, number in enumerate(numbers)}


def travel(track: dict[int, np.ndarray]) -> float:
    """How far the hand moved, in wrist-normalised units.

    Used to decide which hand made the sign. Normalising first makes the
    comparison independent of how close the hand was to the camera.
    """
    vectors = [normalize_landmarks(track[number]) for number in sorted(track)]
    vectors = [v for v in vectors if v is not None]
    if len(vectors) < 2:
        return 0.0
    total = 0.0
    for previous, current in zip(vectors, vectors[1:]):
        step = np.subtract(current, previous).reshape(-1, 3)
        total += float(np.linalg.norm(step, axis=1).mean())
    return total


def resample(vectors: list[list[float]], frames: int = FRAMES) -> np.ndarray | None:
    """Linear interpolation to a fixed number of frames.

    Recordings vary from 10 to 30 frames; the model needs a fixed input size.
    Interpolating along time keeps the movement, which is the point of a sign.
    """
    if len(vectors) < 2:
        return None
    array = np.asarray(vectors, dtype=np.float32)
    source = np.linspace(0.0, 1.0, len(array))
    target = np.linspace(0.0, 1.0, frames)
    out = np.empty((frames, FEATURE_COUNT), dtype=np.float32)
    for feature in range(FEATURE_COUNT):
        out[:, feature] = np.interp(target, source, array[:, feature])
    return out


def one_sequence(path: Path) -> tuple[np.ndarray | None, dict]:
    """Read one recording and return a 32 x 63 sequence plus what had to change."""
    frame = pd.read_parquet(path)
    tracks = {hand: hand_tracks(frame, hand) for hand in HAND_TYPES}
    motion = {hand: travel(track) for hand, track in tracks.items()}

    usable = {hand: track for hand, track in tracks.items() if len(track) >= 8}
    if not usable:
        return None, {"reason": "no hand with 8+ frames", "motion": motion}

    active = max(usable, key=lambda hand: motion[hand])
    track = usable[active]
    vectors = []
    for number in sorted(track):
        vector = normalize_landmarks(track[number])
        if vector is not None:
            vectors.append(vector)

    sequence = resample(vectors)
    if sequence is None:
        return None, {"reason": "fewer than 2 normalisable frames", "motion": motion}

    flipped = active == "left_hand"
    if flipped:
        # Mirror across x so a left-handed signer looks right-handed.
        sequence[:, 0::3] *= -1.0

    return sequence, {
        "active_hand": active,
        "flipped": flipped,
        "frames": len(vectors),
        "motion": motion,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=0, help="stop after N files (debugging)")
    args = parser.parse_args()

    if not (RAW / "train.csv").exists():
        raise SystemExit(f"{RAW / 'train.csv'} is missing. Run: python scripts/fetch_datasets.py words")

    rows = [row for row in read_csv() if row["sign"] in WORD_SIGNS]
    present = sorted({row["path"] for row in rows})
    on_disk = [row for row in rows if (RAW / row["path"]).exists()]

    print(f"{len(rows)} sequences labelled with our {len(WORD_SIGNS)} signs")
    print(f"{len({row['participant_id'] for row in rows})} participants in train.csv")
    print(f"{len({row['path'] for row in on_disk})} of {len(present)} files downloaded")
    if not on_disk:
        raise SystemExit("Nothing downloaded. Run: python scripts/fetch_datasets.py words")

    if args.limit:
        on_disk = on_disk[: args.limit]

    labels = [sign for sign in WORD_SIGNS if any(row["sign"] == sign for row in on_disk)]
    index = {sign: position for position, sign in enumerate(labels)}

    sequences: list[np.ndarray] = []
    targets: list[int] = []
    participants: list[str] = []
    stats: dict[str, dict] = defaultdict(lambda: {"kept": 0, "dropped": 0, "frames": [],
                                                  "left": 0, "motion_share": []})
    dropped_reasons: Counter = Counter()

    for count, row in enumerate(on_disk, start=1):
        sequence, info = one_sequence(RAW / row["path"])
        entry = stats[row["sign"]]
        if sequence is None:
            entry["dropped"] += 1
            dropped_reasons[info["reason"]] += 1
            continue

        sequences.append(sequence)
        targets.append(index[row["sign"]])
        participants.append(row["participant_id"])
        entry["kept"] += 1
        entry["frames"].append(info["frames"])
        if info["active_hand"] == "left_hand":
            entry["left"] += 1
        motion = info["motion"]
        total = motion.get("left_hand", 0.0) + motion.get("right_hand", 0.0)
        if total > 0:
            entry["motion_share"].append(motion.get("left_hand", 0.0) / total)

        if count % 100 == 0:
            print(f"\r  {count}/{len(on_disk)} sequences", end="", flush=True)

    print()
    if not sequences:
        raise SystemExit("No usable sequences.")

    X = np.stack(sequences).astype(np.float32)
    y = np.asarray(targets, dtype=np.int32)
    people = np.array(participants)

    DEST.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(DEST, X=X, y=y, participants=people, labels=np.array(labels),
                        normalizer=np.array(NORMALIZER), frames=np.array(FRAMES))

    summary = {}
    for sign, entry in stats.items():
        shares = entry["motion_share"]
        summary[sign] = {
            "kept": entry["kept"],
            "dropped": entry["dropped"],
            "mean_frames": round(float(np.mean(entry["frames"])), 1) if entry["frames"] else None,
            "min_frames": int(min(entry["frames"])) if entry["frames"] else None,
            "max_frames": int(max(entry["frames"])) if entry["frames"] else None,
            "signed_with_left_hand": entry["left"],
            # Share of the sequence's total hand movement that came from the left
            # hand. Near 0.5 means the sign genuinely used both hands, which a
            # one-hand model cannot see.
            "mean_left_motion_share": round(float(np.mean(shares)), 3) if shares else None,
        }

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({
        "source": "kaggle asl-signs competition (hand landmarks only)",
        "sequences": int(len(X)),
        "frames_per_sequence": FRAMES,
        "features_per_frame": FEATURE_COUNT,
        "users": int(len(set(participants))),
        "labels": labels,
        "per_sign": summary,
        "dropped_reasons": dict(dropped_reasons),
        "normalizer": NORMALIZER,
        "note": (
            "Face and pose landmarks were discarded. Each sequence was reduced to the hand "
            "that moved most, mirrored if it was the left hand, and resampled to 32 frames."
        ),
    }, indent=2), encoding="utf-8")

    print(f"wrote {DEST}  X={X.shape}  labels={len(labels)}  signers={len(set(participants))}")
    print(f"wrote {REPORT}")
    for sign, entry in summary.items():
        share = entry["mean_left_motion_share"]
        flag = "  <- two-handed" if share is not None and share > 0.35 else ""
        print(f"  {sign:<9} kept {entry['kept']:>4}  frames ~{entry['mean_frames']}  "
              f"left-motion {share}{flag}")


if __name__ == "__main__":
    main()
