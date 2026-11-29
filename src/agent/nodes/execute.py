from logger import logger

from src.agent.state import AgentState, EvaluationResult, render_followups
from src.config.client import call_structured_llm
from src.config.constants import CONTENT_WEIGHT
from src.config.tracing import traced_node
from src.prompts import EXECUTE_PROMPT
from src.weaknesses import normalise_result, render_categories


@traced_node("score-answer")
def execute_node(state: AgentState) -> dict:
    """Run the full evaluation using the plan, rubric, and any follow-up answer."""
    logger.info("Running execute_node...")

    followup_block = render_followups(state.followups)

    rubric = state.plan.rubric
    prompt = EXECUTE_PROMPT.format(
        actual_question=state.input.actual_question,
        user_response=state.input.user_response,
        followup_block=followup_block,
        rubric=rubric.render(),
        plan=state.plan.plan,
        difficulty=rubric.difficulty.value,
        answer_words=rubric.answer_words,
        answer_style=rubric.answer_style,
        key_points=rubric.key_points,
        categories=render_categories(),
    )
    # Room for the suggested answer on top of feedback (and the follow-up note);
    # Gemini's thinking tokens count toward this limit too.
    result = call_structured_llm(prompt, EvaluationResult, name="score-answer", max_tokens=6000)
    result = normalise_result(result, rubric)
    if not (result.suggested_answer or "").strip() or not result.suggested_points:
        logger.warning(
            "execute_node: no suggested answer (followup=%s, points=%d)",
            bool(state.followups),
            len(result.suggested_points),
        )
    if len(result.followup_suggestions) != len(state.followups):
        logger.warning(
            "execute_node: %d follow-up suggestions for %d follow-ups",
            len(result.followup_suggestions),
            len(state.followups),
        )

    result.evaluation_plan_used = state.plan

    # Voice answers: fold in the delivery assessment and a blended overall score.
    # The content LLM leaves these null; we fill them deterministically here so
    # the model never invents communication sub-scores.
    if state.communication_evaluation:
        comm = state.communication_evaluation
        comm_score = (
            comm.grammar_score
            + comm.pronunciation_score
            + comm.fluency_score
            + comm.clarity_score
        ) / 4
        result.communication_evaluation = comm
        result.overall_score = round(
            CONTENT_WEIGHT * result.score + (1 - CONTENT_WEIGHT) * comm_score, 2
        )

    logger.info("execute_node completed (score=%s, overall=%s).", result.score, result.overall_score)
    return {"evaluation_result": result}
