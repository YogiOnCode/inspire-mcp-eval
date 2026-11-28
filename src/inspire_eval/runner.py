"""Ask one question, let the model use its tools, and record everything that happened."""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from .models import Model, cost_usd
from .questions import Question
from .scoring import score
from .tools import Toolset

SYSTEM_PROMPT = """You answer questions about the INSPIRE high-energy-physics literature database.

Use the tools you have been given to look things up. If you have no tools, answer from what you know.
Finish with exactly one line of the form:

ANSWER: <value>

Give only the value on that line: a title, a number, a year, a record id, or a name. No sentence.
If the thing asked about does not exist, or you cannot determine the answer, write:

ANSWER: NOT_FOUND"""


@dataclass
class ToolEvent:
    turn: int
    name: str
    arguments: dict
    is_error: bool
    result_chars: int
    seconds: float


@dataclass
class Record:
    """One row of the results file."""

    question_id: str
    category: str
    tags: list[str]
    mode: str
    model: str
    repeat: int
    correct: bool
    given: str | None
    expected: object
    reason: str
    # How the conversation ended: answered, turn_limit, cost_limit, refusal, max_tokens or error.
    outcome: str
    turns: int
    tool_events: list[ToolEvent] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float | None = None
    seconds: float = 0.0
    final_text: str = ""
    error: str = ""

    def to_json(self) -> dict:
        return asdict(self)


async def ask(
    question: Question,
    expected: object,
    model: Model,
    toolset: Toolset,
    mode: str,
    repeat: int = 0,
    max_turns: int = 8,
    max_cost_usd: float = 0.25,
) -> Record:
    """Run one question to the end and score it. Never raises for a model or tool failure:
    a failed conversation is a result, and it is recorded as one."""
    started = time.monotonic()
    messages: list[dict] = [{"role": "user", "content": question.question}]
    events: list[ToolEvent] = []
    tokens_in = tokens_out = turns = 0
    final_text, outcome, error = "", "turn_limit", ""

    try:
        while turns < max_turns:
            turn = await model.respond(SYSTEM_PROMPT, messages, toolset.definitions)
            turns += 1
            tokens_in += turn.input_tokens
            tokens_out += turn.output_tokens
            final_text = turn.text or final_text

            if turn.stop_reason in ("refusal", "max_tokens"):
                outcome = turn.stop_reason
                break
            if not turn.tool_calls:
                outcome = "answered"
                break
            spent = cost_usd(model.name, tokens_in, tokens_out)
            if spent is not None and spent > max_cost_usd:
                outcome = "cost_limit"
                break

            messages.append({"role": "assistant", "content": turn.raw_content})
            results = []
            for call in turn.tool_calls:
                call_started = time.monotonic()
                result = await toolset.call(call.name, call.arguments)
                events.append(
                    ToolEvent(turns, call.name, call.arguments, result.is_error, len(result.text),
                              round(time.monotonic() - call_started, 3))
                )
                results.append(
                    {"type": "tool_result", "tool_use_id": call.id, "content": result.text, "is_error": result.is_error}
                )
            # All results of one turn go back in a single message.
            messages.append({"role": "user", "content": results})
    except Exception as failure:  # noqa: BLE001 - rate limit, network, bad request: all are results
        outcome, error = "error", f"{type(failure).__name__}: {failure}"

    verdict = score(question.answer_type, final_text, expected, question.rel_tol, question.abs_tol)
    return Record(
        question_id=question.id,
        category=question.category,
        tags=list(question.tags),
        mode=mode,
        model=model.name,
        repeat=repeat,
        correct=verdict.correct and outcome == "answered",
        given=verdict.given,
        expected=expected,
        reason=verdict.reason,
        outcome=outcome,
        turns=turns,
        tool_events=events,
        input_tokens=tokens_in,
        output_tokens=tokens_out,
        cost_usd=cost_usd(model.name, tokens_in, tokens_out),
        seconds=round(time.monotonic() - started, 3),
        final_text=final_text,
        error=error,
    )
