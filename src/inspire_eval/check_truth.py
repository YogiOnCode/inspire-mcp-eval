"""Resolve every question's expected answer against the live INSPIRE API and print it.

    python -m inspire_eval.check_truth

Needs no model and no key. Run it after editing questions.yaml: a question whose ground truth
cannot be computed is a broken question.
"""

from __future__ import annotations

import sys

from .ground_truth import TruthError, resolve
from .inspire_api import InspireAPI
from .questions import load


def main() -> int:
    api = InspireAPI()
    failures = 0
    for q in load():
        try:
            value = resolve(q.truth, api)
            print(f"ok    {q.id:<12} {q.answer_type:<6} {value!r}")
        except (TruthError, KeyError) as error:
            failures += 1
            print(f"FAIL  {q.id:<12} {error}")
    print(f"\n{failures} of {len(load())} questions have no computable ground truth")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
