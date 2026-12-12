"""Follow-ups: every follow-up reaches scoring, and each gets its own suggested answer.

Run:  uv run pytest tests  (no API keys or network needed)
"""

import os

os.environ.setdefault("GEMINI_API_KEY", "test-key")
os.environ.setdefault("EVAL_AGENT_TOKEN", "test-token")

import pytest  # noqa: E402
from pydantic import ValidationError  # noqa: E402

from src.agent.nodes import followup as followup_mod  # noqa: E402
from src.agent.state import (  # noqa: E402
    AgentState,
    EvaluationResult,
    FollowupTurn,
    UserInput,
    render_followups,
)
from src.prompts import EXECUTE_PROMPT  # noqa: E402


def _state(**kw) -> AgentState:
    user = UserInput(actual_question="what is a cache?", user_response="it stores stuff", difficulty="medium", domain="backend")
    return AgentState(input=user, **kw)


def test_render_followups_lists_every_round_and_marks_skips():
    text = render_followups(
        [FollowupTurn(question="how do you invalidate it?", answer="ttl"), FollowupTurn(question="what about stampedes?")]
    )
    assert "1. Q: how do you invalidate it?" in text
    assert "A: ttl" in text
    assert "2. Q: what about stampedes?" in text
    assert "skipped" in text
    assert render_followups([]) == ""


def test_ask_followup_appends_instead_of_overwriting(monkeypatch):
    monkeypatch.setattr(followup_mod, "interrupt", lambda _payload: "second answer")
    first = FollowupTurn(question="first?", answer="first answer")
    state = _state(followups=[first], followup_question="second?", awaiting_followup_answer=True, iteration=1)

    update = followup_mod.ask_followup_node.__wrapped__(state)

    assert [f.question for f in update["followups"]] == ["first?", "second?"]
    assert [f.answer for f in update["followups"]] == ["first answer", "second answer"]
    assert update["iteration"] == 2


def test_evaluation_result_requires_followup_suggestions():
    base = dict(
        score=7, is_correct=True, feedback="ok", suggested_answer="a", suggested_points=["p"],
        weakness_categories=[], criterion_scores=[],
    )
    with pytest.raises(ValidationError):
        EvaluationResult(**base)
    result = EvaluationResult(**base, followup_suggestions=[{"question": "q?", "suggested_answer": "a"}])
    assert result.followup_suggestions[0].suggested_answer == "a"


def test_execute_prompt_asks_for_followup_suggestions():
    assert "followup_suggestions" in EXECUTE_PROMPT
    assert "{followup_block}" in EXECUTE_PROMPT


# --- follow-up gate -------------------------------------------------------

from src.agent.state import FollowupDecision  # noqa: E402
from src.prompts import FOLLOWUP_PROMPT  # noqa: E402


def _gate(state, monkeypatch, decision=None):
    """Run the gate with a stubbed LLM; returns (update, prompts the LLM saw)."""
    seen = []

    def fake_llm(prompt, schema, name):
        seen.append(prompt)
        return decision

    monkeypatch.setattr(followup_mod, "call_structured_llm", fake_llm)
    return followup_mod.followup_gate_node.__wrapped__(state), seen


def test_gate_asks_when_model_returns_a_question(monkeypatch):
    decision = FollowupDecision(reason="trails off", should_ask_followup=True, suggested_followup_question="  Can you finish that?  ")
    update, _ = _gate(_state(), monkeypatch, decision)
    assert update["awaiting_followup_answer"] is True
    assert update["followup_question"] == "Can you finish that?"


@pytest.mark.parametrize("question", [None, "", "   "])
def test_gate_does_not_pause_on_an_empty_question(monkeypatch, question):
    decision = FollowupDecision(reason="unclear", should_ask_followup=True, suggested_followup_question=question)
    update, _ = _gate(_state(), monkeypatch, decision)
    assert update["awaiting_followup_answer"] is False
    assert "followup_question" not in update


def test_gate_skips_the_llm_for_a_blank_answer(monkeypatch):
    user = UserInput(actual_question="what is a cache?", user_response="   ", difficulty="medium", domain="backend")
    update, seen = _gate(AgentState(input=user), monkeypatch)
    assert update["awaiting_followup_answer"] is False
    assert seen == []


def test_gate_prompt_fences_candidate_text_and_lists_prior_rounds(monkeypatch):
    decision = FollowupDecision(reason="clear", should_ask_followup=False)
    state = _state(followups=[FollowupTurn(question="how do you invalidate it?")], iteration=1)
    _, seen = _gate(state, monkeypatch, decision)
    prompt = seen[0]
    assert "<candidate_answer>\nit stores stuff\n</candidate_answer>" in prompt
    assert "1. Q: how do you invalidate it?" in prompt
    assert "skipped" in prompt


def test_gate_prompt_marks_no_prior_followups(monkeypatch):
    decision = FollowupDecision(reason="clear", should_ask_followup=False)
    _, seen = _gate(_state(), monkeypatch, decision)
    assert "<previous_followups>\n(none)\n</previous_followups>" in seen[0]


def test_followup_prompt_formats_with_only_the_expected_fields():
    FOLLOWUP_PROMPT.format(actual_question="q", user_response="a", prior_followup="(none)", rubric="r")


def test_followup_decision_puts_reason_first():
    # Structured output is generated in field order; reasoning before the verdict.
    assert list(FollowupDecision.model_fields)[0] == "reason"
