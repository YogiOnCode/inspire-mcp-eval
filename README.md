# inspire-mcp-eval

Tests for the [INSPIRE MCP server](https://github.com/inspirehep/inspirehep-mcp) that check one thing:
when a language model uses the server's tools, does it get the right answer?

Status: the question set and the scoring are done. The runner and first results come next.

## Method

1. The 42 questions are in [`questions/questions.yaml`](questions/questions.yaml). Each one carries the
   INSPIRE REST query that produces its expected answer, so nothing goes stale as citation counts move.
   Most are about little-known records, so a model cannot answer from memory. A few well-known ones are
   kept as controls and tagged `famous`. Questions the server cannot answer, because its output leaves
   the field out, are tagged `gap`.
2. The model may only use the MCP server, and ends its reply with `ANSWER: <value>` or
   `ANSWER: NOT_FOUND`.
3. Scoring is plain code: exact match for ids and years, a tolerance for counts, normalised text for
   titles. No second model judges the answers.

## Run

No API key is needed for this part.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux or macOS: source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                          # scoring tests, no network
python -m inspire_eval.check_truth # computes every expected answer from the live INSPIRE API
```

Responses are cached under `.cache/` and requests are spaced out.

## Plan

- [x] Question set with computed answers
- [x] Scoring and tests
- [ ] Runner against the hosted server, with tool calls, time and cost logged per question
- [ ] Results for two models, with each wrong answer read and classified
- [ ] Keyword search against embedding search on a set of INSPIRE abstracts

## Licence

MIT. INSPIRE data is used through its public API under INSPIRE's terms.
