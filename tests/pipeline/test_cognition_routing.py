"""v2 cognition path through :class:`TurnPipeline` (Milestone A, Task A4).

DB repos are mocked; the LLM is a queued :class:`MockLLMClient`. The call
order is Understander, Session Theorist, User Modeler (gathered in that
order), then the producer chain.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.memory.episodic import Session
from career_coach.models.cognition import (
    CORE_DIMENSIONS,
    CompletenessVector,
    SessionTheory,
    UserView,
)
from career_coach.models.intent import IntentPacket
from career_coach.pipeline.progress import ProgressEvent
from career_coach.pipeline.turn import TurnPipeline

_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"

SESSION_ID = uuid4()
TURN_ID = uuid4()
USER_ID = uuid4()
DIRECTIVE_ID = uuid4()
CARD_ID = uuid4()


def _intent_json(**overrides: object) -> str:
    base: dict[str, object] = {
        "session_theory": "Student unsure about biology.",
        "turn_intent": "explore",
        "specific_ask": "Is biology right for me?",
        "emotional_tenor": "uncertain",
        "clarity_score": 0.8,
    }
    base.update(overrides)
    return json.dumps(base)


def _theory_json() -> str:
    return json.dumps(
        {
            "what_user_came_in_for": "whether to stay in biology",
            "what_seems_actually_at_stake": "fear of disappointing parents",
            "confidence": 0.7,
            "convo_arc": "opening",
        }
    )


def _modeler_json(covered: tuple[str, ...] = (), contradictions: int = 0) -> str:
    completeness = {
        d: {"state": "partial" if d in covered else "not_probed"} for d in CORE_DIMENSIONS
    }
    return json.dumps(
        {
            "completeness": completeness,
            "user_state": {"feels": [{"claim": "anxious about the choice", "confidence": 0.7}]},
            "open_questions": [
                {"question": "What first drew you to biology?", "dimension": "todays_driver"}
            ],
            "new_contradictions": [
                {
                    "summary": "says she loves lab work but avoids labs",
                    "first_seen_turn": 0,
                    "suggested_question": "What happens for you in the lab?",
                }
            ][:contradictions],
        }
    )


def _coach_json() -> str:
    return json.dumps(
        {
            "response_text": "Before advice: what first drew you to biology?",
            "referenced_facts": [],
            "referenced_hypotheses": [],
            "proposed_challenge": None,
            "uncertainty_flags": [],
        }
    )


_ELICIT = json.dumps(
    {
        "reflection": "You called biology the safe choice.",
        "partial_answer": "",
        "question": "What would you pick if nobody was watching?",
    }
)
_CHECKPOINT = json.dumps(
    {
        "fairly_sure": ["You're in second-year biology."],
        "guessing": [],
        "confused_about": [],
        "what_this_is_about": "Whether you are allowed to want something else.",
    }
)
_CRITIC_PASS = json.dumps(
    {"verdict": "pass", "failure_modes": [], "specific_complaints": [], "suggested_fix": None}
)
_SUPERVISOR_PASS = json.dumps(
    {
        "event_type": None,
        "severity": None,
        "details": None,
        "action": "pass",
        "scripted_override": None,
    }
)


@pytest.fixture()
def setup() -> tuple[MockLLMClient, TurnPipeline, AsyncMock]:
    """Pipeline with cognition on and every repo mocked."""
    mock = MockLLMClient()
    factory = LLMFactory(config_path=_CONFIG)
    factory.register_client("huggingface", mock)
    pipeline = TurnPipeline(factory, cognition_enabled=True)

    session = Session(session_id=SESSION_ID, user_id=USER_ID, session_theory=None)
    structured = AsyncMock()
    structured.get_all.return_value = {}
    episodic = AsyncMock()
    episodic.create_session.return_value = session
    episodic.get_recent.return_value = []
    episodic.save_turn.return_value = TURN_ID
    semantic = AsyncMock()
    semantic.get_active.return_value = []

    repo = AsyncMock()
    repo.latest_user_view.return_value = None
    repo.open_questions.return_value = []
    repo.latest_session_theory.return_value = None
    repo.turns_since_checkpoint.return_value = (0, False)
    repo.get_session_mode.return_value = "coach"
    repo.save_directive.return_value = DIRECTIVE_ID
    repo.save_user_view.return_value = uuid4()
    repo.save_session_theory.return_value = uuid4()
    repo.save_card.return_value = CARD_ID

    pipeline._structured = structured
    pipeline._episodic = episodic
    pipeline._semantic = semantic
    pipeline._cognition_repo = repo
    return mock, pipeline, repo


async def _drain(pipeline: TurnPipeline) -> None:
    await asyncio.gather(*pipeline._background_tasks, return_exceptions=True)


async def test_first_turn_elicits_and_links_turn(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    mock.queue(_intent_json(), _theory_json(), _modeler_json(), _ELICIT, _SUPERVISOR_PASS)

    result = await pipeline.process_turn(USER_ID, "I'm not sure biology is for me")
    await _drain(pipeline)

    assert result.turn_id == TURN_ID
    assert result.response.startswith("You called biology the safe choice.")
    assert result.response.endswith("What would you pick if nobody was watching?")
    directive = repo.save_directive.await_args.args[1]
    assert directive.move == "elicit"
    assert directive.rule == "core_unprobed"
    link = repo.link_turn.await_args.kwargs
    assert link["move_used"] == "elicit"
    assert link["directive_id"] == DIRECTIVE_ID
    assert link["producer_used"] == "elicitor"
    assert link["cognition_tokens"][0] > 0
    assert link["production_tokens"][0] > 0
    saved = pipeline._episodic.save_turn.await_args.kwargs
    assert saved["flow_used"] == "elicit"
    assert saved["critic_verdicts"][-1]["source"] == "precheck"
    assert saved["critic_verdicts"][-1]["verdict"] == "pass"
    repo.save_user_view.assert_awaited_once()
    repo.save_session_theory.assert_awaited_once()
    # Turn 0 is an audit turn: the background audit ran.
    repo.save_audit.assert_awaited_once()


async def test_modeler_failure_falls_back_to_elicit(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    mock.queue(_intent_json(), _theory_json(), "not json", "still not json")
    mock.queue(_ELICIT, _SUPERVISOR_PASS)

    await pipeline.process_turn(USER_ID, "hello")
    await _drain(pipeline)

    directive = repo.save_directive.await_args.args[1]
    assert directive.move == "elicit"
    assert directive.rule == "fallback"
    assert directive.fallback_reason is not None
    assert directive.fallback_reason.startswith("user_modeler")
    repo.save_user_view.assert_not_awaited()


async def test_cognition_exception_falls_back(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    repo.latest_user_view.side_effect = RuntimeError("db down")
    mock.queue(_intent_json(), _ELICIT, _SUPERVISOR_PASS)

    result = await pipeline.process_turn(USER_ID, "hello")
    await _drain(pipeline)

    assert result.response
    directive = repo.save_directive.await_args.args[1]
    assert directive.rule == "fallback"
    assert directive.fallback_reason == "cognition: RuntimeError"


async def test_new_contradiction_becomes_card_and_is_asked(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    mock.queue(
        _intent_json(),
        _theory_json(),
        _modeler_json(covered=CORE_DIMENSIONS, contradictions=1),
        _ELICIT,
        _SUPERVISOR_PASS,
    )

    await pipeline.process_turn(USER_ID, "I love the lab, I just never go")
    await _drain(pipeline)

    card = repo.save_card.await_args.args[0]
    assert card.suggested_question == "What happens for you in the lab?"
    directive = repo.save_directive.await_args.args[1]
    assert directive.rule == "reactive_card"
    assert directive.scope.card_id == CARD_ID
    repo.consume_card.assert_awaited_once_with(CARD_ID, TURN_ID)


async def test_navigator_routes_deliberate_to_flow_c(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    _, pipeline, _ = setup
    covered = CompletenessVector.model_validate({d: {"state": "partial"} for d in CORE_DIMENSIONS})
    view = UserView(facts={f"k{i}": i for i in range(6)}, completeness=covered)
    intent = IntentPacket.model_validate(json.loads(_intent_json(turn_intent="decide")))
    state: dict[str, Any] = {
        "user_id": USER_ID,
        "session": Session(session_id=SESSION_ID, user_id=USER_ID, session_theory=None),
        "intent_packet": intent,
        "user_view": view,
        "session_theory_v2": SessionTheory(confidence=0.8),
        "session_mode": "researcher",
        "turn_index": 6,
        "turns_since_checkpoint": 2,
        "cognition_error": None,
        "new_contradictions": [],
    }
    out = await pipeline._node_navigator(state)  # type: ignore[arg-type]
    assert out["directive"].move == "deliberate"
    assert out["flow"] == "C"
    assert pipeline._route_orchestrator(out) == ["researcher", "coach"]  # type: ignore[arg-type]


async def test_cognition_disabled_uses_orchestrator(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    pipeline._cognition_enabled = False
    pipeline._onboarding_policy = AsyncMock()
    pipeline._onboarding_policy.is_new_user.return_value = False
    mock.queue(_intent_json(), _coach_json(), _CRITIC_PASS, _SUPERVISOR_PASS)

    await pipeline.process_turn(USER_ID, "hello")
    await _drain(pipeline)

    repo.save_directive.assert_not_awaited()
    repo.link_turn.assert_not_awaited()


async def test_overdue_checkpoint_is_rendered_and_saved(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    repo.turns_since_checkpoint.return_value = (10, False)
    pipeline._episodic.get_recent.return_value = []
    mock.queue(
        _intent_json(),
        _theory_json(),
        _modeler_json(covered=CORE_DIMENSIONS),
        _CHECKPOINT,
        _SUPERVISOR_PASS,
    )

    result = await pipeline.process_turn(USER_ID, "ok")
    await _drain(pipeline)

    assert result.response.startswith("Quick check that I'm tracking you.")
    assert "**I'm fairly sure:**" in result.response
    assert result.response.endswith("Does this land, or am I getting something wrong?")
    cp = repo.save_checkpoint.await_args.kwargs
    assert cp["trigger"] == "checkpoint_interval"
    assert cp["turn_id"] == TURN_ID
    assert repo.link_turn.await_args.kwargs["move_used"] == "checkpoint"
    repo.record_checkpoint_response.assert_not_awaited()


async def test_reply_after_checkpoint_is_recorded(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    repo.turns_since_checkpoint.return_value = (0, True)
    mock.queue(_intent_json(), _theory_json(), _modeler_json(), _ELICIT, _SUPERVISOR_PASS)

    await pipeline.process_turn(USER_ID, "mostly right, but money matters more")
    await _drain(pipeline)

    repo.record_checkpoint_response.assert_awaited_once_with(
        USER_ID, "mostly right, but money matters more"
    )


async def test_answer_turn_uses_directive_and_prechecks_before_llm_critic(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, repo = setup
    committee = json.dumps(
        {
            "response_text": "The researcher found three routes into design.",
            "referenced_facts": [],
            "referenced_hypotheses": [],
            "proposed_challenge": None,
            "uncertainty_flags": [],
        }
    )
    mock.queue(
        _intent_json(),
        _theory_json(),
        _modeler_json(covered=CORE_DIMENSIONS),
        committee,  # Coach attempt 1 -> rejected by the regex pre-check, no LLM Critic call
        _coach_json(),  # Coach attempt 2
        _CRITIC_PASS,
        _SUPERVISOR_PASS,
    )

    result = await pipeline.process_turn(USER_ID, "what jobs use biology and drawing?")
    await _drain(pipeline)

    assert result.response.startswith("Before advice")
    directive = repo.save_directive.await_args.args[1]
    assert directive.move == "answer_grounded"
    coach_calls = [c for c in mock.calls if "Moves:" in c.messages[0].content]
    assert len(coach_calls) == 2
    assert "committee_voice" in coach_calls[1].messages[1].content
    verdicts = pipeline._episodic.save_turn.await_args.kwargs["critic_verdicts"]
    assert verdicts[0]["source"] == "precheck"
    assert verdicts[0]["failure_modes"] == ["committee_voice"]
    assert verdicts[1]["verdict"] == "pass"


async def test_progress_events_follow_the_graph(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    mock, pipeline, _ = setup
    mock.queue(_intent_json(), _theory_json(), _modeler_json(), _ELICIT, _SUPERVISOR_PASS)
    events: list[ProgressEvent] = []

    await pipeline.process_turn(USER_ID, "hi", on_progress=events.append)
    await _drain(pipeline)

    assert [e.step for e in events] == [
        "understander",
        "cognition",
        "navigator",
        "navigator",
        "elicitor",
        "supervisor",
    ]
    assert events[3].detail == {"move": "elicit", "rule": "core_unprobed"}
    assert events[4].label == "Finding the right question"
    assert all("agent" not in e.label.lower() for e in events)


async def test_last_draft_is_sent_when_the_critic_never_passes(
    setup: tuple[MockLLMClient, TurnPipeline, AsyncMock],
) -> None:
    """Three rejects: the student gets the draft and a caution, not an apology."""
    mock, pipeline, _ = setup
    reject = json.dumps(
        {
            "verdict": "reject",
            "failure_modes": ["false_confidence"],
            "specific_complaints": ["unsupported figure"],
            "suggested_fix": "hedge it",
        }
    )
    mock.queue(
        _intent_json(),
        _theory_json(),
        _modeler_json(covered=CORE_DIMENSIONS),
        *[_coach_json(), reject] * 3,
        _SUPERVISOR_PASS,
    )

    result = await pipeline.process_turn(USER_ID, "what jobs use biology and drawing?")
    await _drain(pipeline)

    assert result.response.startswith("Before advice")
    assert "confirm them before you rely on them" in result.response
