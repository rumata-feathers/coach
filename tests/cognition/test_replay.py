"""Cognition replay over a logged transcript (the Milestone A gate)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

from career_coach.cognition.replay import (
    CognitionReplayer,
    LoggedFact,
    LoggedTurn,
    completeness_code,
)
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.cognition import CORE_DIMENSIONS, CompletenessVector

_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"
_T0 = datetime(2026, 5, 1, tzinfo=UTC)


@pytest.fixture(autouse=True)
def _no_db_logging() -> Iterator[None]:
    with patch("career_coach.agents.base.Agent.log_call", new_callable=AsyncMock):
        yield


def _intent(turn_intent: str = "explore") -> dict[str, object]:
    return {
        "session_theory": "",
        "turn_intent": turn_intent,
        "specific_ask": "what should I study",
        "emotional_tenor": "unsure",
        "clarity_score": 0.8,
    }


def _theory() -> str:
    return json.dumps({"what_user_came_in_for": "study choice", "confidence": 0.7})


def _modeler(covered: tuple[str, ...], contradiction: bool = False) -> str:
    return json.dumps(
        {
            "completeness": {
                d: {"state": "partial" if d in covered else "not_probed"} for d in CORE_DIMENSIONS
            },
            "new_contradictions": (
                [{"summary": "x vs y", "first_seen_turn": 1, "suggested_question": "X or Y?"}]
                if contradiction
                else []
            ),
        }
    )


def _turn(i: int, intent: dict[str, object] | None = None) -> LoggedTurn:
    return LoggedTurn(
        turn_index=i,
        user_message=f"message {i}",
        assistant_message=f"reply {i}",
        intent_packet=intent if intent is not None else _intent(),
        flow_used="B",
        created_at=_T0 + timedelta(minutes=i),
    )


async def test_replay_carries_state_and_consumes_reactive_question() -> None:
    mock = MockLLMClient()
    factory = LLMFactory(config_path=_CONFIG)
    factory.register_client("huggingface", mock)
    mock.queue(
        _theory(),
        _modeler(()),  # turn 0: nothing known -> elicit
        _theory(),
        _modeler(CORE_DIMENSIONS, contradiction=True),  # turn 1: card -> elicit it
        _theory(),
        _modeler(CORE_DIMENSIONS),  # turn 2: card consumed -> answer
    )
    facts = [
        LoggedFact(key="age", value=19, created_at=_T0),
        LoggedFact(key="city", value="Riga", created_at=_T0 + timedelta(minutes=2)),
    ]

    rows = await CognitionReplayer(factory).replay([_turn(2), _turn(0), _turn(1)], facts)

    assert [(r.turn_index, r.move, r.rule) for r in rows] == [
        (0, "elicit", "core_unprobed"),
        (1, "elicit", "reactive_card"),
        (2, "answer_grounded", "default_answer"),
    ]
    assert rows[1].carried == ["X or Y?"]
    assert rows[1].new_contradictions == ["x vs y"]
    # Facts are revealed by time: "city" appears only from turn 2.
    modeler_prompts = [c.messages[-1].content for c in mock.calls[1::2]]
    assert "Riga" not in modeler_prompts[0]
    assert "Riga" in modeler_prompts[2]


async def test_replay_skips_turns_without_intent_and_marks_fallback() -> None:
    mock = MockLLMClient()
    factory = LLMFactory(config_path=_CONFIG)
    factory.register_client("huggingface", mock)
    mock.queue(_theory(), "garbage", "garbage")

    rows = await CognitionReplayer(factory).replay([_turn(0), _turn(1, intent={})])

    assert len(rows) == 1
    assert rows[0].rule == "fallback"
    assert rows[0].fallback_reason is not None


def test_completeness_code() -> None:
    vector = CompletenessVector.model_validate(
        {"todays_driver": {"state": "sufficient"}, "values_articulated": {"state": "contradictory"}}
    )
    assert completeness_code(vector) == "S-!----"
