"""Tests for the local-only session save endpoint.

    python scripts/test_sessions_api.py

The endpoint exists so a recording can be saved straight into data/sessions/
while the app runs on the developer's machine. That makes it a write primitive,
so the tests are about who may call it and what may be written, not only about
the happy path: the deployed app must answer 404, and a malformed payload must
never reach the disk.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import re
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import config  # noqa: E402
import app.main as main  # noqa: E402

failures = 0


def check(name: str, condition: bool, detail: str = "") -> None:
    global failures
    if condition:
        print(f"ok   {name}")
        return
    failures += 1
    print(f"FAIL {name}" + (f"\n  {detail}" if detail else ""))


class FakeRequest:
    """Enough of a starlette Request for the loopback guard."""

    def __init__(self, host: str = "127.0.0.1", headers: dict | None = None):
        self.client = type("Client", (), {"host": host})()
        self.headers = headers or {}


def payload(labels: tuple[str, ...] = ("A", "B")) -> dict:
    return {
        "schema": "slr-samples/1",
        "normalizer": config.NORMALIZER,
        "samples": [
            {"label": label, "kind": "letter", "frames": [[0.1] * 63, [0.2] * 63]}
            for label in labels
        ],
    }


def raises_400(sample: dict) -> bool:
    try:
        main._validate_session(sample)
    except HTTPException as error:
        return error.status_code in (400, 413)
    return False


def guard_tests() -> None:
    saved_render = os.environ.pop("RENDER", None)
    try:
        check("loopback is allowed", main._sessions_allowed(FakeRequest()))
        check(
            "a forwarded address is refused",
            not main._sessions_allowed(FakeRequest(headers={"x-forwarded-for": "1.2.3.4"})),
        )
        check(
            "a non-loopback client is refused",
            not main._sessions_allowed(FakeRequest(host="10.0.0.5")),
        )
        check(
            "a foreign origin is refused",
            not main._sessions_allowed(FakeRequest(headers={"origin": "https://example.com"})),
        )
        check(
            "the local origin is allowed",
            main._sessions_allowed(FakeRequest(headers={"origin": "http://127.0.0.1:8000"})),
        )
        os.environ["RENDER"] = "true"
        check("Render is refused", not main._sessions_allowed(FakeRequest()))
    finally:
        os.environ.pop("RENDER", None)
        if saved_render is not None:
            os.environ["RENDER"] = saved_render


def validation_tests() -> None:
    counts = main._validate_session(payload())
    check("a good payload counts holds", counts == {"A": 1, "B": 1}, str(counts))

    bad_schema = payload()
    bad_schema["schema"] = "other"
    check("a foreign schema is refused", raises_400(bad_schema))

    bad_normalizer = payload()
    bad_normalizer["normalizer"] = "wrist-scale-v0"
    check("a stale normalizer is refused", raises_400(bad_normalizer))

    no_samples = payload()
    no_samples["samples"] = []
    check("an empty recording is refused", raises_400(no_samples))

    short_frame = payload()
    short_frame["samples"][0]["frames"] = [[0.0] * 62]
    check("a 62-number frame is refused", raises_400(short_frame))

    nan_frame = payload()
    nan_frame["samples"][0]["frames"] = [[math.nan] * 63]
    check("a non-finite landmark is refused", raises_400(nan_frame))

    unknown_label = payload(("J",))
    check("an unsupported letter is refused", raises_400(unknown_label))

    huge = payload()
    huge["samples"][0]["frames"] = [[1e9] * 63]
    check("an out-of-range landmark is refused", raises_400(huge))


def save_tests() -> None:
    with tempfile.TemporaryDirectory() as folder:
        original = config.SESSIONS
        config.SESSIONS = Path(folder)
        try:
            body = main.SessionRequest(
                purpose="check", note="F square on", payload=payload(("F", "T"))
            )
            result = asyncio.run(main.save_session(body, FakeRequest()))

            path = Path(folder) / result["file"]
            check("the file is written", path.is_file(), result["file"])
            check(
                "the name is server-generated",
                bool(re.fullmatch(r"\d{8}-\d{6}-check-f-square-on\.json", result["file"])),
                result["file"],
            )
            check("the hold count is returned", result["holds"] == 2, str(result["holds"]))
            check(
                "the sha1 matches the file",
                result["sha1"] == hashlib.sha1(path.read_bytes()).hexdigest(),
            )

            log = Path(folder) / "log.jsonl"
            entries = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
            check("the log records the save", entries[-1]["file"] == result["file"])

            listing = main.list_sessions(FakeRequest())
            check("the listing returns it", listing["sessions"][0]["file"] == result["file"])

            client = TestClient(main.app)
            response = client.post(
                "/api/sessions",
                json={"purpose": "check", "note": "remote", "payload": payload()},
            )
            check("a non-local client gets 404", response.status_code == 404, str(response.status_code))

            before = len(list(Path(folder).glob("*.json")))
            asyncio.run(main.save_session(body, FakeRequest()))
            check("a second save does not overwrite", len(list(Path(folder).glob("*.json"))) == before + 1)
        finally:
            config.SESSIONS = original


def main_tests() -> int:
    guard_tests()
    validation_tests()
    save_tests()
    print(failures and f"\n{failures} check(s) failed." or "\nAll session endpoint checks passed.")
    return failures


if __name__ == "__main__":
    raise SystemExit(main_tests())
