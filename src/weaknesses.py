"""Weakness categories and the clean-up applied to every scoring result.

Each weakness the scorer writes is also tagged with one category from a fixed
list, and each rubric criterion gets its own score. The web app counts the
categories across a user's answers to find their habits ("skips the
trade-offs" in 6 of the last 10 answers) and averages the criterion scores into
a skill profile. Both only work if the lists line up, so ``normalise_result``
fixes what the model gets slightly wrong instead of failing the run.
"""

from logger import logger

from src.agent.state import CriterionScore, EvaluationResult, Rubric, WeaknessCategory

# What each category means, for the scoring prompt. Keep these short and distinct.
CATEGORY_DEFINITIONS: dict[WeaknessCategory, str] = {
    WeaknessCategory.no_tradeoffs: "makes a choice without naming what it costs or comparing alternatives",
    WeaknessCategory.missing_edge_cases: "ignores edge cases, failure modes or what breaks the approach",
    WeaknessCategory.vague_no_example: "stays general; no concrete example, number or walkthrough",
    WeaknessCategory.poor_structure: "hard to follow; no clear order or summary",
    WeaknessCategory.no_reasoning: "states what without explaining why or how it works",
    WeaknessCategory.shallow: "correct but too thin for this difficulty; key parts left out",
    WeaknessCategory.factual_error: "says something wrong",
    WeaknessCategory.off_question: "drifts from or does not answer what was asked",
    WeaknessCategory.missing_impact: "a story with no clear result, outcome or what was learned",
    WeaknessCategory.other: "none of the above",
}


def render_categories() -> str:
    """The category list as prompt text."""
    return "\n".join(f"  - {c.value}: {CATEGORY_DEFINITIONS[c]}" for c in WeaknessCategory)


def _key(name: str) -> str:
    return " ".join(name.lower().split())


def normalise_result(result: EvaluationResult, rubric: Rubric) -> EvaluationResult:
    """Line the categories up with the weaknesses, and the criterion scores up with the rubric.

    - categories: one per weakness; missing ones become ``other``, extras are dropped;
    - criterion scores: only the rubric's criteria (matched ignoring case and spacing),
      in rubric order, named exactly as the rubric names them, clamped to 0-10;
      the first score wins if a criterion is repeated.
    """
    cats = list(result.weakness_categories)
    if len(cats) != len(result.weaknesses):
        logger.warning(
            "normalise_result: %d weakness categories for %d weaknesses", len(cats), len(result.weaknesses)
        )
        cats = (cats + [WeaknessCategory.other] * len(result.weaknesses))[: len(result.weaknesses)]

    given: dict[str, float] = {}
    for c in result.criterion_scores:
        given.setdefault(_key(c.name), c.score)
    scores = [
        CriterionScore(name=crit.name, score=round(min(10.0, max(0.0, float(given[_key(crit.name)]))), 1))
        for crit in rubric.criteria
        if _key(crit.name) in given
    ]
    unknown = set(given) - {_key(c.name) for c in rubric.criteria}
    if unknown or len(scores) != len(rubric.criteria):
        logger.warning(
            "normalise_result: %d of %d criteria scored; unknown names: %s",
            len(scores),
            len(rubric.criteria),
            sorted(unknown),
        )

    return result.model_copy(update={"weakness_categories": cats, "criterion_scores": scores})
