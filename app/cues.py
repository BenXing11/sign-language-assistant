"""Turns a hearing person's sentence into something a Deaf signer can show.

This is deliberately *not* an LLM. The shortlist of word signs is fixed, so
mapping a word to a sign is a dictionary lookup, and whether a word can be
fingerspelled is a fact about the classifier (J and Z need motion). An LLM
guessing here would invent signs that do not exist and could not be checked.

Whisper supplies the words; this module decides how each one would be shown.
"""

from __future__ import annotations

import re

from app import config

# Anything that is not a letter or an apostrophe is a word boundary: "pharmacy,"
# and "pharmacy." are the same word to a signer.
_SPLIT = re.compile(r"[^A-Za-z0-9']+")


def _clean(word: str) -> str:
    return word.strip("'").lower()


def _phrases() -> list[tuple[tuple[str, ...], str]]:
    """Sign labels that take more than one spoken word, longest first.

    "thank you" is one sign in the dataset's vocabulary (the token "thankyou"),
    and Whisper writes it as two words. Matching it as a phrase keeps the sign
    instead of fingerspelling "thank" and "you" separately.
    """
    found = [
        (tuple(_clean(part) for part in label.split()), token)
        for token, label in config.WORD_LABELS.items()
        if " " in label
    ]
    return sorted(found, key=lambda item: -len(item[0]))


PHRASES = _phrases()


def _letters_for(word: str) -> tuple[list[str], list[str]]:
    """The letters to show, and the ones this classifier cannot show."""
    supported = set(config.LETTERS)
    shown: list[str] = []
    unsupported: list[str] = []
    for char in word.upper():
        if char in supported:
            shown.append(char)
        elif char.isalpha() and char not in unsupported:
            unsupported.append(char)
    return shown, unsupported


def _sign(word: str, token: str) -> dict:
    return {
        "word": word,
        "kind": "sign",
        "token": token,
        "label": config.WORD_LABELS.get(token, token),
    }


def _spell(word: str) -> dict:
    letters, unsupported = _letters_for(word)
    if not letters:
        # Digits and symbols have no class in the model. Say so rather than
        # silently dropping the word.
        return {"word": word, "kind": "unsupported", "reason": "no letters"}
    if not word.replace("'", "").isalpha():
        # Mixed input like "room12" would otherwise be shown as "ROOM", losing
        # part of the word without saying so.
        return {"word": word, "kind": "unsupported", "reason": "digits or symbols"}
    return {
        "word": word,
        "kind": "fingerspell",
        "letters": letters,
        "unsupported": unsupported,
    }


def cues_for(text: str) -> dict:
    """One cue per spoken word, in order, with multi-word signs kept whole."""
    raw_words = [part for part in _SPLIT.split(text) if _clean(part)]
    cues: list[dict] = []

    position = 0
    while position < len(raw_words):
        for phrase, token in PHRASES:
            window = tuple(_clean(part) for part in raw_words[position : position + len(phrase)])
            if window == phrase:
                spoken = " ".join(raw_words[position : position + len(phrase)])
                cues.append(_sign(spoken, token))
                position += len(phrase)
                break
        else:
            word = raw_words[position]
            cleaned = _clean(word)
            cues.append(
                _sign(word, cleaned) if cleaned in config.WORD_SIGNS else _spell(word)
            )
            position += 1

    signs = sum(1 for cue in cues if cue["kind"] == "sign")
    spelled = sum(1 for cue in cues if cue["kind"] == "fingerspell")
    return {
        "text": text.strip(),
        "cues": cues,
        "summary": {
            "words": len(raw_words),
            "signs": signs,
            "fingerspelled": spelled,
            "unsupported": sum(1 for cue in cues if cue["kind"] == "unsupported"),
        },
        "word_signs": list(config.WORD_SIGNS),
    }
