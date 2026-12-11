"""Checkpointer producer (SPEC_v2 §5.6)."""

from __future__ import annotations

import json
from uuid import uuid4

from career_coach.agents.checkpointer import Checkpointer, CheckpointOutput
from career_coach.cognition.context_slicing import Consumer, context_slice_for
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.cognition import Contradiction, SessionTheory, UserView
from career_coach.models.cognition_io import ProducerInput
from career_coach.models.directive import Directive, DirectiveScope
from career_coach.models.user_model import Hypothesis


def _input(rule: str = "checkpoint_interval") -> ProducerInput:
    view = UserView(
        facts={"study_year": 2},
        hypotheses=[
            Hypothesis(hypothesis_id=uuid4(), statement="Drawing energises you.", confidence=0.4)
        ],
        contradictions=[Contradiction(summary="money vs passion", first_seen_turn=2)],
    )
    theory = SessionTheory(what_seems_actually_at_stake="Permission to change course.")
    return ProducerInput(
        directive=Directive(
            move="checkpoint", scope=DirectiveScope(primary_question="x"), rationale="r", rule=rule
        ),
        user_message="ok",
        context=context_slice_for(Consumer.CHECKPOINTER, view, theory),
        turn_index=10,
    )


async def test_renders_spec_layout(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(
        json.dumps(
            {
                "fairly_sure": ["You're in year two.", " ", "a", "b", "c", "d"],
                "guessing": ["Drawing matters more than you say."],
                "confused_about": [],
                "what_this_is_about": "Whether you can change course.",
            }
        )
    )
    out = await Checkpointer(factory).run(_input("checkpoint_confusion"))
    text = out.response_text
    assert text.startswith("I want to pause for a second")
    assert "**I'm guessing:**\n- Drawing matters more than you say." in text
    assert "**I'm confused about:**" not in text
    assert text.count("\n- ") == 5  # 4 sure (blank dropped, capped) + 1 guess
    assert text.endswith("Does this land, or am I getting something wrong?")
    assert out.precheck_failures == []


async def test_question_inside_items_triggers_retry(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    bad = {"fairly_sure": ["Are you in year two?"], "what_this_is_about": "x"}
    good = {"fairly_sure": ["You're in year two."], "what_this_is_about": "x"}
    mock_llm.queue(json.dumps(bad), json.dumps(good))
    out = await Checkpointer(factory).run(_input())
    assert out.retry_count == 1
    assert out.precheck_failures == []


async def test_parse_failure_falls_back_to_user_model(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue("x", "x")
    out = await Checkpointer(factory).run(_input())
    assert out.fallback_reason == "retry_exhausted"
    assert "study year: 2" in out.response_text
    assert "Drawing energises you." in out.response_text
    assert "money vs passion" in out.response_text
    assert "Permission to change course." in out.response_text


def test_output_trims_lists() -> None:
    out = CheckpointOutput(guessing=["a", "b", "c", "d"], confused_about=["", "x"])
    assert out.guessing == ["a", "b", "c"]
    assert out.confused_about == ["x"]
