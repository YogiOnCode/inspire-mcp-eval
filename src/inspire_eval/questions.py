"""Load and validate the question set."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import yaml

CATEGORIES = ("lookup", "author", "search", "recency", "journal", "multi_step", "not_found")
ANSWER_TYPES = ("text", "number", "year", "id", "arxiv")
TAGS = ("famous", "gap")
DEFAULT_PATH = Path(__file__).resolve().parents[2] / "questions" / "questions.yaml"


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    question: str
    answer_type: str
    truth: dict
    rel_tol: float = 0.0
    abs_tol: float = 0.0
    note: str = ""
    tools_expected: tuple[str, ...] = field(default_factory=tuple)
    tags: tuple[str, ...] = field(default_factory=tuple)


def load(path: str | Path = DEFAULT_PATH) -> list[Question]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    questions: list[Question] = []
    seen: set[str] = set()
    for item in raw["questions"]:
        q = Question(
            id=item["id"],
            category=item["category"],
            question=item["question"].strip(),
            answer_type=item["answer_type"],
            truth=item["truth"],
            rel_tol=float(item.get("rel_tol", 0.0)),
            abs_tol=float(item.get("abs_tol", 0.0)),
            note=item.get("note", ""),
            tools_expected=tuple(item.get("tools_expected", ())),
            tags=tuple(item.get("tags", ())),
        )
        if q.id in seen:
            raise ValueError(f"duplicate question id {q.id}")
        if q.category not in CATEGORIES:
            raise ValueError(f"{q.id}: unknown category {q.category}")
        if q.answer_type not in ANSWER_TYPES:
            raise ValueError(f"{q.id}: unknown answer_type {q.answer_type}")
        if not set(q.tags) <= set(TAGS):
            raise ValueError(f"{q.id}: unknown tag in {q.tags}")
        if "expect" not in q.truth and not {"path", "extract"} <= q.truth.keys():
            raise ValueError(f"{q.id}: truth needs path and extract, or expect")
        seen.add(q.id)
        questions.append(q)
    return questions
