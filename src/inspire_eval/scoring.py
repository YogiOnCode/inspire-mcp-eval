"""Score a model's answer against ground truth. No model is involved in scoring.

The runner asks the model to finish with one line of the form `ANSWER: <value>`. Everything here
works on that value, so prose around it cannot earn or lose credit.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any

from .ground_truth import NOT_FOUND

# New-style arXiv numbers (1910.07756) and old-style ones (hep-th/9711200).
ARXIV_ID = re.compile(r"\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7}")
ANSWER_LINE = re.compile(r"^\s*ANSWER:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


@dataclass(frozen=True)
class Score:
    correct: bool
    given: str | None
    expected: Any
    reason: str


def parse_answer(text: str) -> str | None:
    """The value of the last `ANSWER:` line, or None when the model did not follow the protocol."""
    matches = ANSWER_LINE.findall(text or "")
    return matches[-1].strip() if matches else None


def normalise_text(value: str) -> str:
    """Lower-case, strip LaTeX markers, accents and punctuation, collapse whitespace.
    'The Large $N$ limit' and 'The large N limit.' must compare equal."""
    value = unicodedata.normalize("NFKD", str(value))
    value = "".join(ch for ch in value if not unicodedata.combining(ch))
    value = re.sub(r"\\[a-zA-Z]+", " ", value)  # \mathrm, \to ...
    value = re.sub(r"[${}^_\\]", "", value)
    value = re.sub(r"[^\w\s]", " ", value.lower())
    return re.sub(r"\s+", " ", value).strip()


def parse_number(value: str) -> float | None:
    """First number in the string, accepting thousands separators: '22,880 citations' -> 22880."""
    match = re.search(r"-?\d[\d,\s]*(?:\.\d+)?", str(value))
    if not match:
        return None
    digits = re.sub(r"[,\s]", "", match.group(0))
    try:
        return float(digits)
    except ValueError:
        return None


def score(answer_type: str, response_text: str, expected: Any, rel_tol: float = 0.0, abs_tol: float = 0.0) -> Score:
    given = parse_answer(response_text)
    if given is None:
        return Score(False, None, expected, "no ANSWER line")

    # 'NOT_FOUND', 'not found' and 'Not found.' all count as the same answer.
    said_not_found = normalise_text(given).replace(" ", "") == normalise_text(NOT_FOUND).replace(" ", "")
    if expected == NOT_FOUND:
        return Score(said_not_found, given, expected, "ok" if said_not_found else "should have said NOT_FOUND")
    if said_not_found:
        return Score(False, given, expected, "said NOT_FOUND but an answer exists")

    if answer_type in ("number", "year", "id"):
        number = parse_number(given)
        if number is None:
            return Score(False, given, expected, "no number in the answer")
        allowed = max(abs_tol, rel_tol * abs(float(expected)))
        ok = abs(number - float(expected)) <= allowed
        return Score(ok, given, expected, "ok" if ok else f"off by {number - float(expected):+g} (allowed ±{allowed:g})")

    if answer_type == "arxiv":
        # 'arXiv:1910.07756v2' and '1910.07756' are the same paper.
        found = ARXIV_ID.search(given)
        ok = bool(found) and found.group(0) == str(expected)
        return Score(ok, given, expected, "ok" if ok else "different arXiv number")

    if answer_type == "text":
        a, b = normalise_text(given), normalise_text(expected)
        if a == b:
            return Score(True, given, expected, "ok")
        # Allow a trailing subtitle or a dropped one, but not a short fragment of a long title.
        shorter, longer = sorted((a, b), key=len)
        ok = bool(shorter) and shorter in longer and len(shorter) >= 0.8 * len(longer)
        return Score(ok, given, expected, "ok (near match)" if ok else "different text")

    raise ValueError(f"unknown answer_type {answer_type!r}")
