from logger import logger
from langgraph.types import interrupt

from src.agent.state import AgentState, AudioAnalysis, Difficulty, FollowupDecision, FollowupTurn, render_followups
from src.config.client import call_gemini_audio, call_structured_llm
from src.config.tracing import traced_node
from src.prompts import AUDIO_PROMPT, FOLLOWUP_PROMPT
from src.rubrics import fetch_rubric


@traced_node("decide-followup")
def followup_gate_node(state: AgentState) -> dict:
    """Decide - before scoring - whether a clarifying follow-up is needed.

    Runs again after each answered follow-up. Stops asking once the response is
    clear enough or ``max_iterations`` is reached.
    """
    logger.info("Running followup_gate_node (iteration=%s)...", state.iteration)

    prior = render_followups(state.followups)

    # Free static lookup - no LLM call. Reused by plan_node so it need not refetch.
    rubric = state.rubric or fetch_rubric(state.input.domain, state.input.difficulty)

    # The caller is waiting on this node. When no follow-up can be asked, don't
    # spend an LLM call finding that out: easy mode never asks one (same policy
    # as the web app's own evaluator), and a spent budget can't ask another.
    if state.input.difficulty == Difficulty.easy or state.iteration >= state.max_iterations:
        logger.info("followup_gate_node: no follow-up possible, proceeding to scoring.")
        return {"rubric": rubric, "awaiting_followup_answer": False}

    # A blank answer (e.g. a silent recording) has nothing to clarify: a follow-up
    # would only re-ask the question. Score it as it is.
    if not (state.input.user_response or "").strip():
        logger.info("followup_gate_node: blank answer, proceeding to scoring.")
        return {"rubric": rubric, "awaiting_followup_answer": False}

    prompt = FOLLOWUP_PROMPT.format(
        actual_question=state.input.actual_question,
        user_response=state.input.user_response or "",
        prior_followup=prior.strip() or "(none)",
        rubric=rubric.render(),
    )
    decision = call_structured_llm(prompt, FollowupDecision, name="decide-followup")

    question = (decision.suggested_followup_question or "").strip()
    if decision.should_ask_followup and question and state.iteration < state.max_iterations:
        logger.info("followup_gate_node: follow-up required.")
        return {
            "rubric": rubric,
            "followup_decision": decision,
            "followup_question": question,
            "awaiting_followup_answer": True,
        }

    logger.info("followup_gate_node: proceeding to scoring.")
    return {
        "rubric": rubric,
        "followup_decision": decision,
        "awaiting_followup_answer": False,
    }


@traced_node("ask-followup")
def ask_followup_node(state: AgentState) -> dict:
    """Pause the graph and surface the follow-up question to the caller.

    ``interrupt`` suspends execution; the value passed to ``resume`` becomes the
    return of this call when the graph is re-invoked. The reply may be a plain
    text string, or ``{"audio_path": "...", "answer": "..." | None}`` for a spoken
    follow-up answer. Text the user reviewed is used as-is; a recording without
    text is transcribed here so downstream nodes see a normal text answer.
    """
    logger.info("Running ask_followup_node - interrupting for follow-up answer.")
    reply = interrupt({"followup_question": state.followup_question})

    if isinstance(reply, dict) and reply.get("answer"):
        answer = reply["answer"]
    elif isinstance(reply, dict) and reply.get("audio_path"):
        logger.info("ask_followup_node: transcribing spoken follow-up answer.")
        analysis = call_gemini_audio(
            AUDIO_PROMPT.format(actual_question=state.followup_question or ""),
            reply["audio_path"],
            AudioAnalysis,
            name="transcribe-followup-audio",
        )
        answer = analysis.transcript
    else:
        answer = reply

    return {
        "followup_answer": answer,
        "followups": [*state.followups, FollowupTurn(question=state.followup_question or "", answer=answer or None)],
        "awaiting_followup_answer": False,
        "iteration": state.iteration + 1,
    }
