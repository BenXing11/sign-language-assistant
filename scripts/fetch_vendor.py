"""Vendor MediaPipe into web/vendor/ so the app runs without a CDN.

The default build loads MediaPipe from jsDelivr. That is fine until the venue
wifi dies, at which point the whole demo is a grey rectangle. Run this once
before judging:

    python scripts/fetch_vendor.py            # download + switch to local files
    python scripts/fetch_vendor.py --restore  # switch back to the CDN

It downloads the exact package version named in web/js/vendor.js, copies the
whole `wasm/` directory the package ships (no guessing at file names), and
rewrites only the two marked blocks in web/js/vendor.js.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
VENDOR_JS = ROOT / "web" / "js" / "vendor.js"
VENDOR_DIR = ROOT / "web" / "vendor"
TASKS_DIR = VENDOR_DIR / "tasks-vision"

PACKAGE = "@mediapipe/tasks-vision"
VERSION = "1.3.0"
CDN_BASE = f"https://cdn.jsdelivr.net/npm/{PACKAGE}@{VERSION}"
MODEL_CDN = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)
LOCAL_BASE = "/web/vendor/tasks-vision"
LOCAL_MODEL = "/web/vendor/hand_landmarker.task"

BASE_BLOCK = re.compile(r"(// <vendor:base>\n).*?(\n// </vendor:base>)", re.S)
MODEL_BLOCK = re.compile(r"(// <vendor:model>\n).*?(\n// </vendor:model>)", re.S)


def fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "sign-language-assistant"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return response.read()


def package_files() -> list[str]:
    """Every file the package ships, read from jsDelivr's own file listing."""
    meta = json.loads(fetch(f"https://data.jsdelivr.com/v1/packages/npm/{PACKAGE}@{VERSION}"))
    names: list[str] = []

    def walk(nodes: list[dict], prefix: str = "") -> None:
        for node in nodes:
            if node["type"] == "directory":
                walk(node["files"], f"{prefix}{node['name']}/")
            else:
                names.append(f"{prefix}{node['name']}")

    walk(meta["files"])
    return names


def download_locally() -> None:
    names = [n for n in package_files() if n == "vision_bundle.mjs" or n.startswith("wasm/")]
    if "vision_bundle.mjs" not in names:
        sys.exit("jsDelivr listing did not include vision_bundle.mjs - aborting rather than guessing.")

    TASKS_DIR.mkdir(parents=True, exist_ok=True)
    for name in names:
        target = TASKS_DIR / name
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"  {PACKAGE}@{VERSION}/{name}")
        target.write_bytes(fetch(f"{CDN_BASE}/{name}"))

    model_path = VENDOR_DIR / "hand_landmarker.task"
    print("  hand_landmarker.task")
    model_path.write_bytes(fetch(MODEL_CDN))

    size_mb = sum(p.stat().st_size for p in VENDOR_DIR.rglob("*") if p.is_file()) / 1e6
    print(f"Saved {size_mb:.1f} MB into web/vendor/")


def rewrite(base: str, model: str) -> None:
    source = VENDOR_JS.read_text(encoding="utf-8")
    source = BASE_BLOCK.sub(rf'\1export const TASKS_VISION_BASE = "{base}";\2', source)
    source = MODEL_BLOCK.sub(rf'\1export const HAND_MODEL_PATH = "{model}";\2', source)
    VENDOR_JS.write_text(source, encoding="utf-8")
    print(f"web/js/vendor.js -> {base}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--restore", action="store_true", help="point back at the CDN")
    args = parser.parse_args()

    if args.restore:
        rewrite(CDN_BASE, MODEL_CDN)
        return

    print(f"Downloading {PACKAGE}@{VERSION} and the hand model...")
    download_locally()
    rewrite(LOCAL_BASE, LOCAL_MODEL)
    print("Done. Reload the page; it now reads MediaPipe from this machine.")


if __name__ == "__main__":
    main()
