"""Run the evaluation and write one JSON line per conversation.

    python -m inspire_eval.run --model claude-haiku-5-5 --mode mcp --ids lookup-01,search-06
    python -m inspire_eval.run --model claude-sonnet-5-5 --mode closed_book --repeats 3 --budget-usd 2

A run can be stopped and started again: conversations already in the output file are skipped.
The API key is read from the environment or from a `.env` file in the working directory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from .ground_truth import TruthError, resolve
from .inspire_api import InspireAPI
from .models import AnthropicModel, Model
from .questions import Question, load
from .runner import Record, ask
from .tools import MCP_URL, MODES, open_toolset


def load_env(path: Path = Path(".env")) -> None:
    """Read KEY=value lines into the environment without overriding what is already set."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        key, sep, value = line.strip().partition("=")
        if sep and key and not key.startswith("#"):
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def done_keys(path: Path) -> set[tuple]:
    if not path.exists():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            if row["outcome"] != "error":  # failed conversations are tried again
                keys.add((row["question_id"], row["mode"], row["model"], row["repeat"]))
    return keys


async def run(
    questions: list[Question],
    model: Model,
    mode: str,
    out: Path,
    repeats: int = 1,
    budget_usd: float = 1.0,
    max_turns: int = 8,
    mcp_url: str = MCP_URL,
    api: InspireAPI | None = None,
) -> list[Record]:
    # Ground truth is computed fresh for the run, so it matches what the model will see.
    api = api or InspireAPI(cache_dir=None)
    skip = done_keys(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    records: list[Record] = []
    spent = 0.0

    async with open_toolset(mode, mcp_url) as toolset:
        with out.open("a", encoding="utf-8") as sink:
            for question in questions:
                try:
                    expected = resolve(question.truth, api)
                except TruthError as error:
                    print(f"skip  {question.id}: no ground truth ({error})", file=sys.stderr)
                    continue
                for repeat in range(repeats):
                    if (question.id, mode, model.name, repeat) in skip:
                        continue
                    if spent >= budget_usd:
                        print(f"stop: budget of ${budget_usd:.2f} reached", file=sys.stderr)
                        return records
                    record = await ask(question, expected, model, toolset, mode, repeat, max_turns)
                    spent += record.cost_usd or 0.0
                    sink.write(json.dumps(record.to_json(), ensure_ascii=False) + "\n")
                    sink.flush()
                    records.append(record)
                    mark = "ok  " if record.correct else "FAIL"
                    print(
                        f"{mark} {question.id:<12} {record.outcome:<10} turns={record.turns} "
                        f"calls={len(record.tool_events)} ${record.cost_usd or 0:.4f}  "
                        f"given={record.given!r} expected={record.expected!r}"
                    )
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="model id, e.g. claude-haiku-5-5")
    parser.add_argument("--mode", choices=MODES, default="mcp")
    parser.add_argument("--ids", default="", help="comma-separated question ids; default is all")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--effort", default="medium", choices=("low", "medium", "high"))
    parser.add_argument("--max-turns", type=int, default=8)
    parser.add_argument("--budget-usd", type=float, default=1.0, help="stop the run when this much is spent")
    parser.add_argument("--mcp-url", default=MCP_URL)
    parser.add_argument("--out", default="", help="results file; default results/<model>-<mode>.jsonl")
    args = parser.parse_args()

    load_env()
    questions = load()
    if args.ids:
        wanted = set(args.ids.split(","))
        questions = [q for q in questions if q.id in wanted]
        if missing := wanted - {q.id for q in questions}:
            parser.error(f"unknown question ids: {sorted(missing)}")
    out = Path(args.out or f"results/{args.model}-{args.mode}.jsonl")
    model = AnthropicModel(args.model, effort=args.effort)
    records = asyncio.run(
        run(questions, model, args.mode, out, args.repeats, args.budget_usd, args.max_turns, args.mcp_url)
    )
    if records:
        right = sum(r.correct for r in records)
        cost = sum(r.cost_usd or 0 for r in records)
        print(f"\n{right} of {len(records)} correct, ${cost:.4f} spent, written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
