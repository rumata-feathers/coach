"""Coach following a v2 Directive (Task A6)."""

from __future__ import annotations

import json

from career_coach.agents.coach import Coach
from career_coach.agents.critic import Critic
from career_coach.cognition.context_slicing import Consumer, context_slice_for
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.agent_io import CoachInput, CoachOutput, CriticInput
from career_coach.models.cognition import CompletenessVector, SessionTheory, UserView
from career_coach.models.directive import Directive, DirectiveScope, VoiceConstraints
from career_coach.models.intent import IntentPacket

_INTENT = IntentPacket(
    session_theory="",
    turn_intent="decide",
    specific_ask="Should I quit biology for design?",
    emotional_tenor="torn",
    clarity_score=0.8,
)
_OUT = json.dumps(
    {
        "response_text": "Partly: it depends on money, which I don't know yet.",
        "referenced_facts": [],
        "referenced_hypotheses": [],
        "proposed_challenge": None,
        "uncertainty_flags": [],
    }
)


def _input(**voice: object) -> CoachInput:
    directive = Directive(
        move="calibrated_partial",
        scope=DirectiveScope(primary_question="Should I quit biology for design?"),
        voice_constraints=VoiceConstraints(
            name_gaps=True,
            must_carry_questions=1,
            **voice,  # type: ignore[arg-type]
        ),
        open_questions_to_carry=["How much does money matter here?", "second"],
        rationale="r",
        rule="decide_not_ready",
    )
    view = UserView(
        facts={"study": "biology, year 2"},
        completeness=CompletenessVector.model_validate(
            {"todays_driver": {"state": "partial"}, "current_path_belief": {"state": "partial"}}
        ),
    )
    ctx = context_slice_for(
        Consumer.COACH, view, SessionTheory(what_seems_actually_at_stake="permission")
    )
    return CoachInput(intent_packet=_INTENT, directive=directive, context=ctx)


async def test_directive_switches_to_system_plus_user_prompt(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue(_OUT)
    out = await Coach(factory).run(_input())
    assert out.response_text.startswith("Partly")
    system, user = mock_llm.calls[0].messages
    assert system.role == "system"
    assert "calibrated_partial" in system.content
    assert "MUST reference at least 2" not in system.content + user.content
    assert "- move: calibrated_partial" in user.content
    assert "values articulated" in user.content  # unprobed gap named in plain words
    assert "How much does money matter here?" in user.content
    assert "second" not in user.content  # only must_carry_questions are carried
    assert "biology, year 2" in user.content


async def test_v1_prompt_without_directive(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(_OUT)
    await Coach(factory).run(CoachInput(intent_packet=_INTENT))
    (msg,) = mock_llm.calls[0].messages
    assert msg.role == "user"
    assert "MUST reference at least 2" in msg.content


async def test_critic_grounding_is_move_conditioned(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    coach_out = CoachOutput.model_validate_json(_OUT)
    mock_llm.queue(
        json.dumps({"verdict": "pass", "failure_modes": [], "specific_complaints": []}),
        json.dumps({"verdict": "pass", "failure_modes": [], "specific_complaints": []}),
    )
    critic = Critic(factory)
    await critic.run(
        CriticInput(coach_output=coach_out, intent_packet=_INTENT, move="calibrated_partial")
    )
    await critic.run(CriticInput(coach_output=coach_out, intent_packet=_INTENT))
    v2_prompt = mock_llm.calls[0].messages[-1].content
    v1_prompt = mock_llm.calls[1].messages[-1].content
    assert 'This turn\'s move is "calibrated_partial"' in v2_prompt
    assert "name at least one thing its\n  answer depends on" in v2_prompt
    assert "≥2 specific items" in v1_prompt
    assert "≥2 specific items" not in v2_prompt
