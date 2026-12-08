"""Download the two datasets into data/raw/ using the Kaggle HTTP API.

    python scripts/fetch_datasets.py letters
    python scripts/fetch_datasets.py words [--per-sign 200]
    python scripts/fetch_datasets.py words --inspect      # vocabulary report only

The Kaggle CLI wraps the same endpoints; this talks to them directly so the
only credential needed is KAGGLE_KEY in .env (no ~/.kaggle/kaggle.json).

The word-sign data belongs to the asl-signs competition and Kaggle refuses the
download until the competition rules are accepted on the account that owns the
token. The API says so plainly (HTTP 403), and this script repeats that message
instead of pretending it worked.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

from app.config import WORD_SIGNS  # noqa: E402

RAW = ROOT / "data" / "raw"
LETTERS_ZIP = RAW / "asl-alphabet.zip"
LETTERS_DIR = RAW / "asl-alphabet"
WORDS_DIR = RAW / "asl-signs"

API = "https://www.kaggle.com/api/v1"
TOKEN = os.getenv("KAGGLE_KEY", "").strip()


def api_get(path: str) -> bytes:
    if not TOKEN:
        raise SystemExit("KAGGLE_KEY is not set in .env")

    # Kaggle answers 429 when a burst of downloads arrives; the fix is to wait
    # and try again rather than to hammer it or to fail the whole run.
    delay = 2.0
    for attempt in range(1, 8):
        request = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {TOKEN}"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                return response.read()
        except urllib.error.HTTPError as error:
            body = error.read().decode("utf-8", "replace")[:300]
            if error.code == 429:
                retry_after = error.headers.get("Retry-After")
                wait = float(retry_after) if retry_after else delay
                # The header can ask for an hour or more. Cap it so the run keeps
                # checking whether the quota has reset instead of sleeping blind.
                wait = min(wait, 900.0)
                print(f"\r  rate limited, waiting {wait:.0f}s (attempt {attempt}/20)", end="", flush=True)
                time.sleep(wait)
                delay = min(delay * 2, 900)
                continue
            if error.code == 403 and "rules" in body:
                raise SystemExit(
                    "Kaggle refused the download (HTTP 403):\n  " + body + "\n\n"
                    "The account that owns KAGGLE_KEY must accept the competition rules at\n"
                    "  https://www.kaggle.com/competitions/asl-signs/rules\n"
                    "and it must be the same account the token was created from."
                ) from error
            raise SystemExit(f"HTTP {error.code} for {path}: {body}") from error

    raise SystemExit(f"HTTP 429 for {path}: still rate limited after 7 attempts")


def api_download(relative_path: str, target: Path) -> int:
    """Download one competition file, unwrapping the zip Kaggle serves it in.

    Two quirks of this API: the whole file path has to be percent-encoded
    (slashes included), and the response is a zip archive even for a single
    file, so the bytes on the wire are not the bytes we want on disk.
    """
    encoded = urllib.parse.quote(relative_path, safe="")
    data = api_get("/competitions/data/download/asl-signs/" + encoded)
    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.namelist()
            if not members:
                raise SystemExit(f"empty archive for {relative_path}")
            data = archive.read(members[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return len(data)


def download_to(path: str, target: Path) -> Path:
    """Stream a large dataset download to disk without holding it in memory."""
    if not TOKEN:
        raise SystemExit("KAGGLE_KEY is not set in .env")
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(f"{API}{path}", headers={"Authorization": f"Bearer {TOKEN}"})
    with urllib.request.urlopen(request, timeout=300) as response, target.open("wb") as handle:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(1 << 20)
            if not chunk:
                break
            handle.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    return target


# --------------------------------------------------------------------- letters


def fetch_letters() -> None:
    """ASL Alphabet: ~87k images, 29 class folders, ~1.1 GB zipped."""
    if (LETTERS_DIR / "asl_alphabet_train").exists():
        print(f"already extracted: {LETTERS_DIR}")
        return

    if not LETTERS_ZIP.exists() or LETTERS_ZIP.stat().st_size < 1_000_000_000:
        print("Downloading ASL Alphabet (~1.1 GB)...")
        download_to("/datasets/download/grassknoted/asl-alphabet", LETTERS_ZIP)

    print("Extracting...")
    LETTERS_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(LETTERS_ZIP) as archive:
        archive.extractall(LETTERS_DIR)

    found = sorted(p.name for p in LETTERS_DIR.rglob("*") if p.is_dir() and len(p.name) <= 6)
    print(f"extracted into {LETTERS_DIR}")
    print("top-level folders:", sorted({p.relative_to(LETTERS_DIR).parts[0] for p in LETTERS_DIR.iterdir()}))


# ----------------------------------------------------------------------- words


def words_available() -> bool:
    """Cheap probe: can this token read the competition's own file list *and*
    download from it? The file list endpoint does not require rules, the
    download does, so probe a 3 KB file."""
    try:
        api_get("/competitions/data/download/asl-signs/sign_to_prediction_index_map.json")
        return True
    except SystemExit as error:
        print(error)
        return False


def read_train_csv() -> list[dict]:
    target = WORDS_DIR / "train.csv"
    if not target.exists() or target.read_bytes()[:2] == b"PK":
        print("Downloading train.csv...")
        api_download("train.csv", target)

    import csv

    with target.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def inspect_vocabulary(rows: list[dict]) -> None:
    counts = Counter(row["sign"] for row in rows)
    participants = defaultdict(set)
    for row in rows:
        participants[row["sign"]].add(row["participant_id"])

    print(f"\n{len(rows)} sequences, {len(counts)} distinct signs, "
          f"{len({r['participant_id'] for r in rows})} participants\n")
    print(f"{'sign':<12}{'sequences':>10}{'signers':>9}   requested?")
    for sign in WORD_SIGNS:
        flag = "yes" if sign in counts else "MISSING"
        print(f"{sign:<12}{counts.get(sign, 0):>10}{len(participants.get(sign, ())):>9}   {flag}")

    missing = [sign for sign in WORD_SIGNS if sign not in counts]
    if missing:
        print(f"\nNot in the vocabulary: {missing}")


def fetch_words(per_sign: int) -> None:
    if not words_available():
        raise SystemExit("Cannot read word-sign data; see the 403 message above.")

    rows = read_train_csv()
    inspect_vocabulary(rows)

    by_sign: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row["sign"] in WORD_SIGNS:
            by_sign[row["sign"]].append(row["path"])

    rng = random.Random(20261208)
    chosen: list[str] = []
    for sign in WORD_SIGNS:
        paths = sorted(by_sign.get(sign, []))
        rng.shuffle(paths)
        chosen.extend(paths[:per_sign])

    print(f"\nDownloading {len(chosen)} parquet files "
          f"({per_sign} per sign, {len(WORD_SIGNS)} signs)...")

    def grab(relative_path: str) -> tuple[str, int]:
        target = WORDS_DIR / relative_path
        if target.exists() and target.read_bytes()[:2] != b"PK":
            return relative_path, target.stat().st_size
        return relative_path, api_download(relative_path, target)

    done = 0
    total_bytes = 0
    failed = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = {pool.submit(grab, path): path for path in chosen}
        for future in as_completed(futures):
            path = futures[future]
            try:
                _, size = future.result()
            except Exception as error:
                failed.append((path, str(error)[:120]))
                continue
            total_bytes += size
            done += 1
            if done % 25 == 0 or done == len(chosen):
                print(f"\r  {done}/{len(chosen)} files, {total_bytes / 1e6:.0f} MB", end="", flush=True)
    print()

    if failed:
        print(f"{len(failed)} file(s) could not be downloaded; re-run to retry them:")
        for path, reason in failed[:5]:
            print(f"  {path}: {reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["letters", "words"])
    parser.add_argument("--per-sign", type=int, default=200, help="word sequences per sign")
    parser.add_argument("--inspect", action="store_true", help="only print the vocabulary report")
    args = parser.parse_args()

    if args.what == "letters":
        fetch_letters()
    elif args.inspect:
        inspect_vocabulary(read_train_csv())
    else:
        fetch_words(args.per_sign)


if __name__ == "__main__":
    main()
