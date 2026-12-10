"""Unit tests for :class:`SessionTheorist` with :class:`MockLLMClient`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from career_coach.agents.session_theorist import SessionTheorist
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.cognition import SessionTheory
from career_coach.models.cognition_io import SessionTheoristInput
from career_coach.models.directive import ContextSlice
from career_coach.models.intent import IntentPacket

_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


def _agent(mock: MockLLMClient) -> SessionTheorist:
    factory = LLMFactory(config_path=_CONFIG)
    factory.register_client("huggingface", mock)
    return SessionTheorist(factory)


def _input(prior: SessionTheory | None = None) -> SessionTheoristInput:
    return SessionTheoristInput(
        user_message="My parents want me to do medicine but I keep drawing instead of studying.",
        intent=IntentPacket(
            session_theory="",
            turn_intent="decide",
            specific_ask="Should I drop medicine for design?",
            emotional_tenor="torn",
            clarity_score=0.7,
        ),
        prior_theory=prior,
        context=ContextSlice(facts={"age": 18}),
        turn_index=2,
    )


_GOOD = json.dumps(
    {
        "what_user_came_in_for": "Whether to switch from medicine to design",
        "what_seems_actually_at_stake": "Permission to disappoint their parents",
        "confidence": 0.45,
        "convo_arc": "exploring",
        "user_demonstrated_landscape_awareness": False,
        "user_waved_off_questions": False,
        "confusion_signals": [],
    }
)


@pytest.mark.asyncio
async def test_parses_theory_and_stamps_turn() -> None:
    mock = MockLLMClient()
    mock.queue(_GOOD)
    result = await _agent(mock).run(_input())
    assert result.value.what_seems_actually_at_stake.startswith("Permission")
    assert result.value.last_updated_turn == 2
    assert result.fallback_reason is None


@pytest.mark.asyncio
async def test_prompt_contains_message_and_prior_theory() -> None:
    mock = MockLLMClient()
    mock.queue(_GOOD)
    prior = SessionTheory(what_user_came_in_for="earlier read", confidence=0.6)
    await _agent(mock).run(_input(prior))
    system, user = mock.calls[0].messages
    assert system.role == "system" and "Session Theorist" in system.content
    assert "keep drawing" in user.content and "earlier read" in user.content


@pytest.mark.asyncio
async def test_fallback_keeps_prior_theory() -> None:
    mock = MockLLMClient()
    mock.queue("garbage")
    mock.queue("still garbage")
    prior = SessionTheory(what_user_came_in_for="earlier read", confidence=0.6)
    result = await _agent(mock).run(_input(prior))
    assert result.fallback_reason == "retry_exhausted"
    assert result.value.what_user_came_in_for == "earlier read"
    assert result.value.confidence == 0.6
    assert result.value.last_updated_turn == 2
