"""Weakness categories and per-criterion scores: lined up with the weaknesses and the rubric.

Run:  uv run pytest tests  (no API keys or network needed)
"""

import os

os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("EVAL_AGENT_TOKEN", "test-token")

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.agent.state import Difficulty, EvaluationResult, WeaknessCategory  # noqa: E402
from src.prompts import EXECUTE_PROMPT  # noqa: E402
from src.rubrics import DOMAINS, fetch_rubric  # noqa: E402
from src.weaknesses import CATEGORY_DEFINITIONS, normalise_result, render_categories  # noqa: E402

RUBRIC = fetch_rubric("system-design", Difficulty.medium)
NAMES = [c.name for c in RUBRIC.criteria]


def _result(**kw) -> EvaluationResult:
    base = dict(
        score=6,
        is_correct=True,
        feedback="ok",
        suggested_answer="a",
        suggested_points=["p"],
        followup_suggestions=[],
        weaknesses=[],
        weakness_categories=[],
        criterion_scores=[],
    )
    return EvaluationResult(**{**base, **kw})


def test_new_fields_are_required():
    with pytest.raises(ValidationError):
        EvaluationResult(
            score=6, is_correct=True, feedback="ok", suggested_answer="a", suggested_points=["p"], followup_suggestions=[]
        )


def test_unknown_category_fails_validation():
    with pytest.raises(ValidationError):
        _result(weaknesses=["x"], weakness_categories=["rambling"])


def test_every_category_has_a_definition_in_the_prompt():
    assert set(CATEGORY_DEFINITIONS) == set(WeaknessCategory)
    text = render_categories()
    for c in WeaknessCategory:
        assert c.value in text
    assert "{categories}" in EXECUTE_PROMPT
    assert "criterion_scores" in EXECUTE_PROMPT


def test_missing_categories_are_padded_with_other():
    r = normalise_result(_result(weaknesses=["a", "b", "c"], weakness_categories=["no_tradeoffs"]), RUBRIC)
    assert r.weakness_categories == [WeaknessCategory.no_tradeoffs, WeaknessCategory.other, WeaknessCategory.other]


def test_extra_categories_are_dropped():
    r = normalise_result(_result(weaknesses=["a"], weakness_categories=["shallow", "factual_error"]), RUBRIC)
    assert r.weakness_categories == [WeaknessCategory.shallow]


def test_criteria_follow_rubric_order_names_and_range():
    # Out of order, odd casing and spacing, one out of range, one unknown, one repeated.
    given = [
        {"name": "  " + NAMES[-1].upper(), "score": 3.84},
        {"name": NAMES[0].title(), "score": 12},
        {"name": "made up", "score": 5},
        {"name": NAMES[0], "score": 1},
    ]
    r = normalise_result(_result(criterion_scores=given), RUBRIC)
    assert [(c.name, c.score) for c in r.criterion_scores] == [(NAMES[0], 10), (NAMES[-1], 3.8)]


def test_negative_scores_clamp_to_zero():
    r = normalise_result(_result(criterion_scores=[{"name": NAMES[1], "score": -2}]), RUBRIC)
    assert [(c.name, c.score) for c in r.criterion_scores] == [(NAMES[1], 0)]


@pytest.mark.parametrize("domain", sorted(DOMAINS))
@pytest.mark.parametrize("level", list(Difficulty))
def test_every_rubric_round_trips(domain, level):
    rubric = fetch_rubric(domain, level)
    full = [{"name": c.name, "score": 7} for c in rubric.criteria]
    r = normalise_result(_result(criterion_scores=full), rubric)
    assert [c.name for c in r.criterion_scores] == [c.name for c in rubric.criteria]
