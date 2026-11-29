# inspire-mcp-eval

Tests for the [INSPIRE MCP server](https://github.com/inspirehep/inspirehep-mcp) that check one thing:
when a language model uses the server's tools, does it get the right answer?

## What was done

1. 52 questions are in [`questions/questions.yaml`](questions/questions.yaml): look up a record, count
   records, find the newest, search by author or journal, follow citations, and ask for things that do
   not exist. Most are about little-known records, so a model cannot answer from memory.
2. Each question carries the INSPIRE REST query that produces its expected answer. The answers are
   computed from the live API when the evaluation runs, so they do not go stale.
3. A model answers every question twice: once with the tools of the hosted server
   (`https://mcp.inspirehep.net/mcp`), and once with a single plain HTTP tool over the INSPIRE REST API.
   The second is the baseline: it shows what the server adds.
4. The model ends its reply with `ANSWER: <value>` or `ANSWER: NOT_FOUND`. Scoring is plain code: exact
   match for ids and years, a tolerance of 1 for counts, normalised text for titles. No second model
   judges the answers.

## Results

Run on 28 and 29 November 2026 against the hosted server.

| Model | Tools | Accuracy (95% interval) | Runs | Tool calls per question | Median time | Cost per question |
|---|---|---|---|---|---|---|
| claude-haiku-5-5 | MCP server | 93% (85% to 99%) | 156 | 1.9 | 3.2 s | $0.0014 |
| claude-haiku-5-5 | Plain API tool | 95% (90% to 99%) | 156 | 3.3 | 3.8 s | $0.0015 |
| claude-sonnet-5-5 | MCP server | 92% (85% to 98%) | 52 | 1.6 | 3.5 s | $0.0215 |
| claude-sonnet-5-5 | Plain API tool | 100% | 52 | 2.2 | 4.5 s | $0.0156 |

Haiku ran every question three times, Sonnet once. Intervals come from resampling the questions.

The server works well. Three of the 52 questions ask for a field that the server's output does not
contain (see below). They were written on purpose, and they account for most of the server's wrong
answers. On the other 49 questions:

| Model | MCP server | Plain API tool |
|---|---|---|
| claude-haiku-5-5 | 145 of 147 runs correct | 139 of 147 |
| claude-sonnet-5-5 | 48 of 49 | 49 of 49 |

The server also needs fewer tool calls: about 40% fewer for the smaller model and 25% fewer for the
larger one.

## Findings

Each one was checked by hand against the hosted server and the INSPIRE API.

**1. The author count is not in the output.** The server returns the first three authors followed by
"et al.". INSPIRE holds the count in `author_count`. Asked how many authors record 1763285 has (45),
both models answered that they could not tell, in 8 of 8 runs over two such questions. On a paper with
235 authors one model guessed 112 from memory.

**2. The page count is not in the output.** INSPIRE holds it in `number_of_pages`. Wrong in 4 of 4 runs.

Both may be deliberate, to keep the output short. If so, the cost is that questions about them cannot be
answered through the server. Adding the two numbers would cost a few characters per record.

**3. The hosted server is older than the code in the repository.** The repository's `search_papers`
description has examples for dates, journals and citations (`de 2023->2026`, `refersto recid ...`). The
hosted server still serves a shorter description without them. Asked for an author's papers from 2015,
one model used `date 2015` (129 records) where `de 2015`, the earliest date, gives 94. The newer
description would likely have prevented that, so these results describe the deployed version only.

**4. In the server's favour: ORCID lookups.** `get_papers_by_author` accepts an ORCID and answers in one
call. With the plain API tool the smaller model needed up to 12 calls for the same questions, ran out of
turns in two runs, and gave a wrong count in three more (279, 0 and "not found" where the answer is 5).

One kind of wrong answer belongs to the model, not the server: asked about an ORCID that no author has, and
told so by the tool, it fell back to a text search and reported an unrelated paper. This happened once through the
server and twice through the plain API tool.

## Limits

One person wrote the questions, and that person is not a physicist: they test whether a model can use
the tools, not physics. 52 questions give wide intervals. Two models from one vendor were tested, against
one version of the hosted server.

## Run it

Every conversation is in [`results/`](results), one JSON line each, with all tool calls, token counts,
time and cost.

```bash
python -m venv .venv
.venv/Scripts/activate            # Linux or macOS: source .venv/bin/activate
pip install -e ".[dev,run]"

pytest -q                          # no network
python -m inspire_eval.check_truth # computes every expected answer from the live INSPIRE API
```

Running the evaluation needs an Anthropic API key, in the environment or in a `.env` file
(`ANTHROPIC_API_KEY=...`):

```bash
python -m inspire_eval.run --model claude-haiku-5-5 --mode mcp --repeats 3 --budget-usd 0.50
python -m inspire_eval.run --model claude-haiku-5-5 --mode raw_api --repeats 3 --budget-usd 0.50
python -m inspire_eval.report "results/*.jsonl"
```

A turn cap, a cost ceiling per question and a budget for the run keep spending bounded. A stopped run
resumes where it left off. The full run above cost under 3 US dollars.

## Next

- Keyword search against embedding search on a set of INSPIRE abstracts

## Licence

MIT. INSPIRE data is used through its public API under INSPIRE's terms.
