"""Turn result files into a short Markdown table.

    python -m inspire_eval.report results/*.jsonl --out report/summary.md
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import random
import statistics
from collections import defaultdict
from pathlib import Path

MODE_ORDER = ("mcp", "raw_api", "closed_book")
MODE_LABEL = {"mcp": "MCP server", "raw_api": "Raw API tool", "closed_book": "No tools"}
BOOTSTRAP_SAMPLES = 2000


def load(paths: list[str]) -> list[dict]:
    """Read result rows. When a conversation appears more than once, the last one wins:
    a failed conversation that was tried again is replaced by the new attempt."""
    rows: dict[tuple, dict] = {}
    for pattern in paths:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            for line in Path(path).read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    rows[(row["model"], row["mode"], row["question_id"], row["repeat"])] = row
    return list(rows.values())


def _per_question(rows: list[dict]) -> dict[str, float]:
    """Share of correct conversations for each question."""
    by_question: dict[str, list[bool]] = defaultdict(list)
    for row in rows:
        by_question[row["question_id"]].append(bool(row["correct"]))
    return {qid: sum(v) / len(v) for qid, v in by_question.items()}


def bootstrap_interval(values: list[float], seed: int = 0) -> tuple[float, float]:
    """95% interval for the mean, resampling questions. Repeats of one question are not independent,
    so the question is the unit that gets resampled, not the conversation."""
    if len(values) < 2:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(BOOTSTRAP_SAMPLES))
    return (means[int(0.025 * BOOTSTRAP_SAMPLES)], means[int(0.975 * BOOTSTRAP_SAMPLES) - 1])


def summarise(rows: list[dict]) -> list[dict]:
    """One summary per model and mode, in a stable order."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in rows:
        groups[(row["model"], row["mode"])].append(row)

    summaries = []
    for (model, mode), group in sorted(groups.items(), key=lambda kv: (kv[0][0], MODE_ORDER.index(kv[0][1]))):
        scored = [r for r in group if r["outcome"] != "error"]
        per_question = _per_question(scored)
        values = list(per_question.values())
        low, high = bootstrap_interval(values)
        costs = [r["cost_usd"] for r in scored if r["cost_usd"] is not None]

        def subset(keep, scored=scored) -> tuple[int, int]:
            chosen = [r for r in scored if keep(r)]
            return (sum(r["correct"] for r in chosen), len(chosen))

        summaries.append(
            {
                "model": model,
                "mode": mode,
                "questions": len(per_question),
                "conversations": len(scored),
                "errors": len(group) - len(scored),
                "accuracy": statistics.fmean(values) if values else float("nan"),
                "low": low,
                "high": high,
                # Share of questions where every repeat gave the same verdict.
                "consistent": statistics.fmean(v in (0.0, 1.0) for v in values) if values else float("nan"),
                "tool_calls": statistics.fmean(len(r["tool_events"]) for r in scored) if scored else 0.0,
                "seconds": statistics.median(r["seconds"] for r in scored) if scored else 0.0,
                "cost_total": sum(costs),
                "cost_each": statistics.fmean(costs) if costs else 0.0,
                "tokens_in": sum(r["input_tokens"] for r in scored),
                "tokens_out": sum(r["output_tokens"] for r in scored),
                "plain": subset(lambda r: not r["tags"]),
                "famous": subset(lambda r: "famous" in r["tags"]),
                "gap": subset(lambda r: "gap" in r["tags"]),
                "by_category": {
                    c: subset(lambda r, c=c: r["category"] == c) for c in sorted({r["category"] for r in scored})
                },
                "outcomes": {o: sum(r["outcome"] == o for r in group) for o in sorted({r["outcome"] for r in group})},
            }
        )
    return summaries


def paired_difference(rows: list[dict], model: str, mode_a: str, mode_b: str) -> dict | None:
    """Accuracy of mode_a minus mode_b on the questions both answered, with a 95% interval."""
    a = _per_question([r for r in rows if r["model"] == model and r["mode"] == mode_a and r["outcome"] != "error"])
    b = _per_question([r for r in rows if r["model"] == model and r["mode"] == mode_b and r["outcome"] != "error"])
    shared = sorted(set(a) & set(b))
    if len(shared) < 2:
        return None
    diffs = [a[q] - b[q] for q in shared]
    low, high = bootstrap_interval(diffs, seed=1)
    return {"model": model, "a": mode_a, "b": mode_b, "n": len(shared), "diff": statistics.fmean(diffs), "low": low, "high": high}


def pct(value: float) -> str:
    return "n/a" if math.isnan(value) else f"{100 * value:.0f}%"


def frac(pair: tuple[int, int]) -> str:
    return f"{pair[0]}/{pair[1]}" if pair[1] else "n/a"


def render_markdown(summaries: list[dict], differences: list[dict]) -> str:
    lines = [
        "| Model | Tools | Accuracy (95% interval) | Questions | Runs | Tool calls | Median time | Cost per run |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in summaries:
        lines.append(
            f"| {s['model']} | {MODE_LABEL[s['mode']]} | {pct(s['accuracy'])} ({pct(s['low'])} to {pct(s['high'])}) "
            f"| {s['questions']} | {s['conversations']} | {s['tool_calls']:.1f} | {s['seconds']:.1f} s | ${s['cost_each']:.4f} |"
        )
    for d in differences:
        lines.append("")
        lines.append(
            f"{d['model']}: {MODE_LABEL[d['a']]} minus {MODE_LABEL[d['b']]} = {100 * d['diff']:+.0f} points "
            f"(95% interval {100 * d['low']:+.0f} to {100 * d['high']:+.0f}, {d['n']} questions)."
        )
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="+", help="result files or glob patterns")
    parser.add_argument("--out", default="report/summary.md")
    args = parser.parse_args()

    rows = load(args.results)
    if not rows:
        parser.error("no result rows found")
    summaries = summarise(rows)
    models = sorted({s["model"] for s in summaries})
    differences = [d for m in models if (d := paired_difference(rows, m, "mcp", "raw_api"))]
    text = render_markdown(summaries, differences)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(text, encoding="utf-8", newline="\n")
    print(text)
    print(f"written: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
