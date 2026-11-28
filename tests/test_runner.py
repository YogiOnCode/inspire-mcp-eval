"""The question loop, tested with a scripted model and a fake toolset: no model, no network."""

import asyncio
import json

from inspire_eval.models import ScriptedModel, ToolCall, Turn, cost_usd
from inspire_eval.questions import Question
from inspire_eval.run import done_keys, run
from inspire_eval.runner import ask
from inspire_eval.tools import NoTools, ToolResult

QUESTION = Question(
    id="q1", category="lookup", question="How many?", answer_type="number", truth={"path": "x", "extract": "n"}
)


class FakeTools:
    def __init__(self, result=None):
        self.definitions = [{"name": "lookup", "description": "", "input_schema": {"type": "object"}}]
        self.result = result or ToolResult('{"n": 45}')
        self.calls = []

    async def call(self, name, arguments):
        self.calls.append((name, arguments))
        return self.result


def tool_turn(call_id="c1"):
    return Turn("", [ToolCall(call_id, "lookup", {"id": 1})], "tool_use", 100, 10, raw_content=[{"type": "tool_use"}])


def test_tool_call_then_answer_is_scored_and_logged():
    model = ScriptedModel([tool_turn(), Turn("It has 45.\nANSWER: 45", [], "end_turn", 150, 20)])
    tools = FakeTools()
    record = asyncio.run(ask(QUESTION, 45, model, tools, "mcp"))
    assert record.correct and record.outcome == "answered"
    assert record.turns == 2 and tools.calls == [("lookup", {"id": 1})]
    assert (record.input_tokens, record.output_tokens) == (250, 30)
    assert record.tool_events[0].name == "lookup" and not record.tool_events[0].is_error
    # The tool result went back to the model in one user message, tied to the call id.
    last = model.seen[1][-1]
    assert last["role"] == "user" and last["content"][0]["tool_use_id"] == "c1"


def test_turn_limit_stops_a_model_that_never_answers():
    model = ScriptedModel([tool_turn(f"c{i}") for i in range(10)])
    record = asyncio.run(ask(QUESTION, 45, model, FakeTools(), "mcp", max_turns=3))
    assert record.outcome == "turn_limit" and record.turns == 3 and not record.correct


def test_tool_error_is_passed_back_and_recorded():
    model = ScriptedModel([tool_turn(), Turn("ANSWER: NOT_FOUND", [], "end_turn")])
    record = asyncio.run(ask(QUESTION, "NOT_FOUND", model, FakeTools(ToolResult("404", is_error=True)), "mcp"))
    assert record.correct and record.tool_events[0].is_error
    assert model.seen[1][-1]["content"][0]["is_error"] is True


def test_a_model_failure_is_a_recorded_result_not_a_crash():
    class Broken:
        name = "broken"

        async def respond(self, system, messages, tools):
            raise RuntimeError("rate limited")

    record = asyncio.run(ask(QUESTION, 45, Broken(), NoTools(), "closed_book"))
    assert record.outcome == "error" and "rate limited" in record.error and not record.correct


def test_refusal_is_not_counted_as_an_answer():
    model = ScriptedModel([Turn("ANSWER: 45", [], "refusal")])
    record = asyncio.run(ask(QUESTION, 45, model, NoTools(), "closed_book"))
    assert record.outcome == "refusal" and not record.correct


def test_cost_uses_list_prices_and_is_unknown_for_unknown_models():
    assert cost_usd("claude-haiku-5-5", 1_000_000, 1_000_000) == 0.60
    assert cost_usd("scripted", 10, 10) is None


class FakeAPI:
    def get(self, path, params=None):
        return {"n": 45}


def test_run_writes_jsonl_and_resumes_without_repeating(tmp_path):
    out = tmp_path / "r.jsonl"
    first = asyncio.run(
        run([QUESTION], ScriptedModel([Turn("ANSWER: 45", [], "end_turn")]), "closed_book", out, repeats=2, api=FakeAPI())
    )
    assert len(first) == 2
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["repeat"] for r in rows] == [0, 1] and rows[0]["correct"] and not rows[1]["correct"]
    assert done_keys(out) == {("q1", "closed_book", "scripted", 0), ("q1", "closed_book", "scripted", 1)}
    again = asyncio.run(run([QUESTION], ScriptedModel([]), "closed_book", out, repeats=2, api=FakeAPI()))
    assert again == []
