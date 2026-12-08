"""Refuse to commit a credential.

Run before every commit:

    python scripts/check_secrets.py

It reads the files git would actually commit (tracked + untracked-but-not-
ignored), so a key in .env is fine while a key pasted into a page is not.
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

PATTERNS = {
    "Groq API key": re.compile(r"gsk_[A-Za-z0-9]{20,}"),
    "Kaggle API token": re.compile(r"KGAT_[a-fA-F0-9]{16,}"),
    "Kaggle legacy key": re.compile(r'"key"\s*:\s*"[a-f0-9]{32}"'),
    "private key block": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
}

BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".pdf",
    ".wasm", ".task", ".onnx", ".pt", ".npz", ".parquet", ".zip",
}


def would_commit() -> list[Path]:
    out = subprocess.run(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        capture_output=True,
        check=True,
    ).stdout
    return [Path(name) for name in out.decode("utf-8").split("\0") if name]


def main() -> int:
    findings: list[str] = []
    for path in would_commit():
        if path.suffix.lower() in BINARY_SUFFIXES or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        for label, pattern in PATTERNS.items():
            for match in pattern.finditer(text):
                line = text.count("\n", 0, match.start()) + 1
                findings.append(f"{path}:{line}  {label}")

    if findings:
        print("Credential-shaped strings in files that would be committed:\n")
        for finding in findings:
            print("  " + finding)
        print("\nRemove them, or move them into .env (gitignored).")
        return 1

    print(f"Clean: {len(would_commit())} files checked, no credentials found.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
