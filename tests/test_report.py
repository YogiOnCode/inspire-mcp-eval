"""The report's arithmetic, on hand-made rows."""

import json
import math

from inspire_eval.report import bootstrap_interval, load, paired_difference, render_markdown, summarise


def row(qid, mode, correct, repeat=0, model="m", outcome="answered", tags=(), category="lookup", cost=0.01):
    return {
        "question_id": qid, "category": category, "tags": list(tags), "mode": mode, "model": model, "repeat": repeat,
        "correct": correct, "given": "x", "expected": "y", "reason": "ok" if correct else "different text",
        "outcome": outcome, "turns": 2, "input_tokens": 100, "output_tokens": 10, "cost_usd": cost, "seconds": 1.5,
        "final_text": "", "error": "",
        "tool_events": [{"turn": 1, "name": "t", "arguments": {"q": "<b>"}, "is_error": False, "result_chars": 5, "seconds": 0.2}],
    }


ROWS = [
    row("q1", "mcp", True), row("q1", "mcp", True, repeat=1),
    row("q2", "mcp", True), row("q2", "mcp", False, repeat=1),
    row("q3", "mcp", False, tags=["gap"]), row("q3", "mcp", False, repeat=1, tags=["gap"]),
    row("q4", "mcp", False, outcome="error"),
    row("q1", "raw_api", True), row("q2", "raw_api", True), row("q3", "raw_api", True, tags=["gap"]),
]


def test_accuracy_is_averaged_over_questions_and_errors_are_left_out():
    mcp = next(s for s in summarise(ROWS) if s["mode"] == "mcp")
    assert mcp["questions"] == 3 and mcp["conversations"] == 6 and mcp["errors"] == 1
    assert abs(mcp["accuracy"] - (1.0 + 0.5 + 0.0) / 3) < 1e-9
    assert abs(mcp["consistent"] - 2 / 3) < 1e-9  # q2 changed its verdict between runs
    assert mcp["gap"] == (0, 2) and mcp["plain"] == (3, 4)
    assert mcp["low"] <= mcp["accuracy"] <= mcp["high"]


def test_modes_come_out_in_a_fixed_order():
    assert [s["mode"] for s in summarise(ROWS)] == ["mcp", "raw_api"]


def test_bootstrap_is_repeatable_and_degenerate_cases_are_handled():
    assert bootstrap_interval([1.0, 0.0, 1.0, 1.0]) == bootstrap_interval([1.0, 0.0, 1.0, 1.0])
    assert bootstrap_interval([1.0, 1.0, 1.0]) == (1.0, 1.0)
    low, high = bootstrap_interval([1.0])
    assert math.isnan(low) and math.isnan(high)  # one question gives no interval


def test_paired_difference_uses_only_shared_questions():
    d = paired_difference(ROWS, "m", "mcp", "raw_api")
    assert d["n"] == 3 and abs(d["diff"] - (0.5 - 1.0)) < 1e-9
    assert paired_difference(ROWS, "m", "mcp", "closed_book") is None


def test_a_retried_conversation_replaces_the_failed_one(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in [row("q1", "mcp", False, outcome="error"), row("q1", "mcp", True)]))
    rows = load([str(path)])
    assert len(rows) == 1 and rows[0]["correct"]


def test_markdown_table_has_one_row_per_model_and_mode():
    table = render_markdown(summarise(ROWS), [paired_difference(ROWS, "m", "mcp", "raw_api")])
    assert table.count("| m |") == 2 and "MCP server minus Raw API tool = -50 points" in table
