"""Checks the speech-to-cue rules without a server or a microphone.

    python scripts/test_cues.py

These are the cases that would embarrass the demo: "thank you" being spelled
letter by letter instead of signed, J and Z silently disappearing, or a number
being shown as if it could be fingerspelled.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.cues import cues_for  # noqa: E402

FAILURES = 0


def check(name: str, actual, expected) -> None:
    global FAILURES
    if actual == expected:
        print(f"ok   {name}")
    else:
        FAILURES += 1
        print(f"FAIL {name}\n  expected {expected!r}\n  actual   {actual!r}")


def kinds(result: dict) -> list[tuple[str, str]]:
    return [(cue["kind"], cue["word"].lower()) for cue in result["cues"]]


check(
    "a single word sign stays a sign",
    kinds(cues_for("hello")),
    [("sign", "hello")],
)

check(
    "'thank you' is one sign, not two spelled words",
    kinds(cues_for("Thank you!")),
    [("sign", "thank you")],
)

check(
    "punctuation does not change the cue",
    kinds(cues_for("Water, please.")),
    [("sign", "water"), ("sign", "please")],
)

check(
    "an unknown word is fingerspelled",
    kinds(cues_for("pharmacy")),
    [("fingerspell", "pharmacy")],
)

pharmacy = cues_for("pharmacy")["cues"][0]
check("fingerspelling has every letter", pharmacy["letters"], list("PHARMACY"))
check("fingerspelling has nothing unsupported", pharmacy["unsupported"], [])

jordan = cues_for("Jordan")["cues"][0]
check("J is kept in the word but marked unsupported", jordan["letters"], list("ORDAN"))
check("J is reported as unsupported", jordan["unsupported"], ["J"])

check(
    "digits are not pretend fingerspelling",
    kinds(cues_for("123")),
    [("unsupported", "123")],
)

mixed = cues_for("Hello, I need water.")
check(
    "a sentence keeps its word order",
    kinds(mixed),
    [
        ("sign", "hello"),
        ("fingerspell", "i"),
        ("fingerspell", "need"),
        ("sign", "water"),
    ],
)
check("summary counts signs", mixed["summary"]["signs"], 2)
check("summary counts spelled words", mixed["summary"]["fingerspelled"], 2)

check("empty text has no cues", cues_for("   ")["cues"], [])

print()
print("All cue checks passed." if not FAILURES else f"{FAILURES} check(s) failed.")
raise SystemExit(1 if FAILURES else 0)
