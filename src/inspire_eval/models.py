"""The model side of the loop, behind one small interface so the loop can be tested without a model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

# US dollars per million tokens (input, output), first-party API list prices on 2026-11-03.
# Used only to report cost; check the current price list before quoting these numbers.
PRICES = {
    "claude-sonnet-5-5": (2.00, 10.00),
    "claude-haiku-5-5": (0.10, 0.50),
    "claude-opus-5-5": (4.00, 20.00),
}


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class Turn:
    """One model response."""

    text: str
    tool_calls: list[ToolCall]
    stop_reason: str
    input_tokens: int = 0
    output_tokens: int = 0
    # What to append to the conversation as the assistant message. Kept as the provider returned it,
    # because thinking blocks must go back unchanged.
    raw_content: Any = field(default=None, repr=False)


class Model(Protocol):
    name: str

    async def respond(self, system: str, messages: list[dict], tools: list[dict]) -> Turn: ...


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float | None:
    """Cost at list price, or None for a model with no known price."""
    if model not in PRICES:
        return None
    price_in, price_out = PRICES[model]
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


class AnthropicModel:
    """Claude through the Messages API.

    No fallback model is configured on purpose: a request the model declines is recorded as a
    refusal, not quietly answered by a different model, since that would corrupt the comparison.
    """

    def __init__(self, name: str, effort: str = "medium", max_tokens: int = 16000) -> None:
        import anthropic

        self.name = name
        self.effort = effort
        self.max_tokens = max_tokens
        # The SDK retries rate limits and server errors itself; allow more attempts for low rate limits.
        self._client = anthropic.AsyncAnthropic(max_retries=6)

    async def respond(self, system: str, messages: list[dict], tools: list[dict]) -> Turn:
        request: dict[str, Any] = {
            "model": self.name,
            "max_tokens": self.max_tokens,
            "system": system,
            "messages": messages,
            "output_config": {"effort": self.effort},
        }
        if tools:
            request["tools"] = tools
        response = await self._client.messages.create(**request)
        return Turn(
            text="".join(block.text for block in response.content if block.type == "text"),
            tool_calls=[
                ToolCall(block.id, block.name, dict(block.input)) for block in response.content if block.type == "tool_use"
            ],
            stop_reason=response.stop_reason or "",
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            raw_content=response.content,
        )


class ScriptedModel:
    """Plays back a fixed list of turns. For tests and for checking the loop against a live server
    without spending anything."""

    def __init__(self, turns: list[Turn], name: str = "scripted") -> None:
        self.name = name
        self._turns = list(turns)
        self.seen: list[list[dict]] = []

    async def respond(self, system: str, messages: list[dict], tools: list[dict]) -> Turn:
        self.seen.append(list(messages))
        if not self._turns:
            return Turn("ANSWER: NOT_FOUND", [], "end_turn")
        return self._turns.pop(0)
