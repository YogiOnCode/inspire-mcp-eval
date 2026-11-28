"""Scoring is plain code and must be right on its own: these tests call no model and no network."""

import pytest

from inspire_eval.ground_truth import NOT_FOUND, TruthError, extract, resolve
from inspire_eval.questions import CATEGORIES, load
from inspire_eval.scoring import normalise_text, parse_answer, parse_number, score


def test_parse_answer_takes_the_last_answer_line():
    text = "I looked it up.\nANSWER: first guess\nOn reflection:\nanswer:  451647 \n"
    assert parse_answer(text) == "451647"


def test_parse_answer_none_when_protocol_not_followed():
    assert parse_answer("The title is The Large N limit.") is None
    assert parse_answer("") is None


def test_latex_and_punctuation_do_not_change_a_title():
    api_title = "The Large $N$ limit of superconformal field theories and supergravity"
    model_title = "The large N limit of superconformal field theories and supergravity."
    assert normalise_text(api_title) == normalise_text(model_title)
    assert score("text", f"ANSWER: {model_title}", api_title).correct


def test_a_fragment_of_a_title_is_not_a_match():
    result = score("text", "ANSWER: A Model", "A Model of Leptons and other things entirely")
    assert not result.correct


def test_a_dropped_trailing_word_is_a_near_match():
    expected = "Observation of a New Boson at a Mass of 125 GeV with the CMS Experiment at the LHC"
    given = "Observation of a New Boson at a Mass of 125 GeV with the CMS Experiment at the"
    assert score("text", f"ANSWER: {given}", expected).correct


@pytest.mark.parametrize(
    "text, expected",
    [("22,880", 22880), ("about 2 932 authors", 2932), ("1967", 1967), ("-3.5", -3.5), ("none", None)],
)
def test_parse_number(text, expected):
    assert parse_number(text) == expected


def test_number_exact_by_default():
    assert score("number", "ANSWER: 2932", 2932).correct
    assert not score("number", "ANSWER: 2931", 2932).correct


def test_number_within_relative_tolerance():
    assert score("number", "ANSWER: 22,700", 22880, rel_tol=0.01).correct
    assert not score("number", "ANSWER: 22,000", 22880, rel_tol=0.01).correct


def test_page_size_is_not_the_total():
    """The classic failure: the model reports the 10 results it saw, not the 213 that exist."""
    assert not score("number", "ANSWER: 10", 213, rel_tol=0.03).correct


def test_not_found_must_be_said_and_must_not_be_said_wrongly():
    assert score("text", "ANSWER: NOT_FOUND", NOT_FOUND).correct
    assert score("id", "answer: not found", NOT_FOUND).correct
    assert not score("text", "ANSWER: Some invented title", NOT_FOUND).correct
    assert not score("id", "ANSWER: NOT_FOUND", 1124337).correct


def test_arxiv_number_ignores_prefix_and_version():
    assert score("arxiv", "ANSWER: arXiv:1910.07756v2", "1910.07756").correct
    assert score("arxiv", "ANSWER: hep-th/9711200", "hep-th/9711200").correct
    assert not score("arxiv", "ANSWER: 1910.07757", "1910.07756").correct
    assert not score("arxiv", "ANSWER: record 1759730", "1910.07756").correct


def test_missing_answer_line_is_wrong_whatever_the_prose_says():
    assert not score("number", "It has 2932 authors.", 2932).correct


def test_extract_paths_and_pipes():
    data = {"hits": {"total": 213, "hits": [{"metadata": {"earliest_date": "1997-11", "authors": [1, 2, 3]}}]}}
    assert extract(data, "hits.total") == 213
    assert extract(data, "hits.hits.0.metadata.earliest_date|year") == 1997
    assert extract(data, "hits.hits.0.metadata.authors|len") == 3
    with pytest.raises(TruthError):
        extract(data, "hits.hits.4.metadata")
    with pytest.raises(TruthError):
        extract(data, "hits.nope")


class FakeAPI:
    def __init__(self, responses):
        self.responses = responses

    def get(self, path, params=None):
        return self.responses[path]


def test_not_found_truth_checks_its_own_premise():
    assert resolve({"expect": "not_found", "path": "literature/9"}, FakeAPI({"literature/9": {"status": 404}})) == NOT_FOUND
    assert resolve({"expect": "not_found", "path": "literature"}, FakeAPI({"literature": {"hits": {"total": 0}}})) == NOT_FOUND
    with pytest.raises(TruthError):
        resolve({"expect": "not_found", "path": "literature/1"}, FakeAPI({"literature/1": {"metadata": {}}}))


def test_question_set_is_well_formed():
    questions = load()
    assert len(questions) >= 40
    assert len({q.id for q in questions}) == len(questions)
    assert {q.category for q in questions} <= set(CATEGORIES)
    # Every category has at least four questions, so one bad question cannot be a whole category.
    counts = {c: sum(q.category == c for q in questions) for c in {q.category for q in questions}}
    assert all(n >= 4 for n in counts.values()), counts
    assert set(counts) == set(CATEGORIES)
    # Controls and server gaps are marked, and stay a small part of the set.
    assert 3 <= sum("famous" in q.tags for q in questions) <= 8
    assert 1 <= sum("gap" in q.tags for q in questions) <= 4
