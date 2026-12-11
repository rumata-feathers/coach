"""Elicitor producer (SPEC_v2 §5.1)."""

from __future__ import annotations

import json

from career_coach.agents.elicitor import Elicitor
from career_coach.cognition.context_slicing import Consumer, context_slice_for
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.cognition import SessionTheory, UserView
from career_coach.models.cognition_io import ProducerInput
from career_coach.models.directive import Directive, DirectiveScope, VoiceConstraints


def _input(*, first_turn: bool = False, carry: list[str] | None = None) -> ProducerInput:
    directive = Directive(
        move="elicit",
        scope=DirectiveScope(primary_question="x", dimension_to_probe="values_articulated"),
        voice_constraints=VoiceConstraints(
            ban_advice_verbs=True, must_carry_questions=1, first_turn_framing=first_turn
        ),
        open_questions_to_carry=carry or [],
        rationale="r",
        rule="core_unprobed",
    )
    ctx = context_slice_for(
        Consumer.ELICITOR, UserView(facts={"age": 19}), SessionTheory(what_user_came_in_for="x")
    )
    return ProducerInput(
        directive=directive, user_message="biology feels safe", context=ctx, turn_index=0
    )


def _draft(reflection: str, question: str, partial: str = "") -> str:
    return json.dumps({"reflection": reflection, "partial_answer": partial, "question": question})


async def test_composes_reflection_and_question(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue(_draft("You called it safe.", "What would feel unsafe but right?"))
    out = await Elicitor(factory).run(_input())
    assert out.response_text == "You called it safe.\n\nWhat would feel unsafe but right?"
    assert out.precheck_failures == []
    assert out.retry_count == 0
    system = mock_llm.calls[0].messages[0].content
    assert "You do not give advice this turn" in system
    assert "values_articulated" in mock_llm.calls[0].messages[1].content


async def test_first_turn_framing_prefix(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(_draft("You called it safe.", "Why now?"))
    out = await Elicitor(factory).run(_input(first_turn=True))
    assert out.response_text.startswith("Before I give you any serious advice")
    assert out.response_text.endswith("Why now?")


async def test_failed_precheck_retries_once_with_feedback(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue(
        _draft("You should study design.", "Why? Or why not?"),
        _draft("Design came up three times.", "What happens when you draw?"),
    )
    out = await Elicitor(factory).run(_input())
    assert out.retry_count == 1
    assert out.precheck_failures == []
    assert out.response_text.endswith("What happens when you draw?")
    retry_prompt = mock_llm.calls[1].messages[1].content
    assert "premature_advice" in retry_prompt
    assert "multiple_questions" in retry_prompt


async def test_second_failure_is_reported_not_hidden(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue(_draft("You should.", "A? B?"), _draft("You should.", "A? B?"))
    out = await Elicitor(factory).run(_input())
    assert out.retry_count == 1
    assert out.precheck_failures == ["multiple_questions", "premature_advice"]


async def test_parse_failure_uses_carried_question(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue("nope", "nope")
    out = await Elicitor(factory).run(_input(carry=["What drew you to the lab?"]))
    assert out.fallback_reason == "retry_exhausted"
    assert out.response_text.endswith("What drew you to the lab?")
    assert out.precheck_failures == []
