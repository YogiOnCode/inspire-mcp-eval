"""Compute the expected answer for a question from the INSPIRE REST API.

A question's `truth` block names an API call and where the answer sits in the response:

    truth:
      path: literature              # or literature/451647, authors, orcid/<id>
      params: {q: "a Maldacena, Juan", sort: mostcited, size: 1, fields: titles}
      extract: hits.hits.0.metadata.titles.0.title

`extract` is a dotted path. Integers index lists. A trailing `|len`, `|year` or `|int` post-processes
the value. `truth: {expect: not_found}` marks questions whose correct answer is "this does not exist".
"""

from __future__ import annotations

from typing import Any

from .inspire_api import InspireAPI

NOT_FOUND = "NOT_FOUND"


class TruthError(RuntimeError):
    """The API answered, but the expected value was not where the question said it would be."""


def extract(data: Any, spec: str) -> Any:
    path, *pipes = spec.split("|")
    value = data
    for token in path.split("."):
        if isinstance(value, list):
            try:
                value = value[int(token)]
            except (ValueError, IndexError) as error:
                raise TruthError(f"no list item {token!r} while reading {spec!r}") from error
        elif isinstance(value, dict):
            if token not in value:
                raise TruthError(f"no key {token!r} while reading {spec!r}")
            value = value[token]
        else:
            raise TruthError(f"cannot descend into {type(value).__name__} at {token!r} in {spec!r}")
    for pipe in pipes:
        if pipe == "len":
            value = len(value)
        elif pipe == "year":
            value = int(str(value)[:4])
        elif pipe == "int":
            value = int(value)
        else:
            raise TruthError(f"unknown post-processing step {pipe!r} in {spec!r}")
    return value


def resolve(truth: dict, api: InspireAPI) -> Any:
    """Return the expected answer for one question."""
    if truth.get("expect") == "not_found":
        # Confirm the premise: the thing really must not exist, or the question is broken.
        data = api.get(truth["path"], truth.get("params"))
        missing = data.get("status") == 404 or data.get("hits", {}).get("total") == 0
        if not missing:
            raise TruthError(f"{truth['path']} exists, so 'not found' is the wrong expected answer")
        return NOT_FOUND
    data = api.get(truth["path"], truth.get("params"))
    if data.get("status") == 404:
        raise TruthError(f"{truth['path']} returned 404")
    return extract(data, truth["extract"])
