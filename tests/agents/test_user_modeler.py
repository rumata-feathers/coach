"""Unit tests for :class:`UserModeler`, its merge rules and the periodic audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from career_coach.agents.user_modeler import (
    UserModeler,
    UserModelerAudit,
    merge_completeness,
)
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.cognition import (
    CompletenessVector,
    Contradiction,
    Coverage,
    OpenQuestion,
    UserView,
)
from career_coach.models.cognition_io import UserModelerInput
from career_coach.models.intent import IntentPacket

_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


def _factory(mock: MockLLMClient) -> LLMFactory:
    factory = LLMFactory(config_path=_CONFIG)
    factory.register_client("huggingface", mock)
    return factory


def _input(prior: UserView) -> UserModelerInput:
    return UserModelerInput(
        user_message="Honestly I only picked CS because my brother did. I love making music.",
        intent=IntentPacket(
            session_theory="",
            turn_intent="reflect",
            specific_ask="Is CS right for me?",
            emotional_tenor="doubtful",
            clarity_score=0.7,
        ),
        prior_view=prior,
        turn_index=3,
    )


def _output(**over: object) -> str:
    base: dict[str, object] = {
        "completeness": {
            "current_path_belief": {"state": "partial", "notes": "CS because brother did"},
            "interests_energy": {"state": "partial", "notes": "loves making music"},
        },
        "user_state": {
            "believes": [
                {
                    "claim": "CS was not their own choice",
                    "confidence": 0.7,
                    "evidence": "picked CS because my brother did",
                }
            ],
            "wants": [],
            "intends": [],
            "feels": [{"claim": "doubtful", "confidence": 0.6, "evidence": "tenor"}],
        },
        "open_questions": [
            {
                "question": "What do you make music with?",
                "dimension": "interests_energy",
                "priority": 2,
            }
        ],
        "new_contradictions": [
            {
                "summary": "Says CS was their choice (turn 1) but now says brother's",
                "first_seen_turn": 3,
            }
        ],
        "corrections": [],
    }
    base.update(over)
    return json.dumps(base)


def test_merge_never_silently_regresses() -> None:
    prior = CompletenessVector(
        values_articulated=Coverage(state="sufficient", last_evidence_turn=1)
    )
    new = CompletenessVector(values_articulated=Coverage(state="partial"))
    merged = merge_completeness(prior, new, 5)
    assert merged.values_articulated.state == "sufficient"
    assert merged.values_articulated.last_evidence_turn == 1


def test_merge_allows_contradictory_and_stamps_turn() -> None:
    prior = CompletenessVector(
        values_articulated=Coverage(state="sufficient", last_evidence_turn=1)
    )
    new = CompletenessVector(values_articulated=Coverage(state="contradictory", notes="x"))
    merged = merge_completeness(prior, new, 5)
    assert merged.values_articulated.state == "contradictory"
    assert merged.values_articulated.last_evidence_turn == 5


@pytest.mark.asyncio
async def test_run_merges_view_and_reports_new_contradictions() -> None:
    mock = MockLLMClient()
    mock.queue(_output())
    prior = UserView(
        facts={"degree": "CS"},
        open_questions_queue=[
            OpenQuestion(question="card", source="reactive", priority=1),
            OpenQuestion(question="stale modeler q", source="modeler"),
        ],
    )
    _, view, new = await UserModeler(_factory(mock)).run(_input(prior))
    assert view.completeness.current_path_belief.state == "partial"
    assert view.completeness.current_path_belief.last_evidence_turn == 3
    assert [q.question for q in view.open_questions_queue] == [
        "card",
        "What do you make music with?",
    ]
    assert view.user_state.believes[0].claim == "CS was not their own choice"
    assert len(new) == 1 and view.contradictions == new


@pytest.mark.asyncio
async def test_known_contradiction_not_duplicated() -> None:
    mock = MockLLMClient()
    mock.queue(_output())
    summary = "Says CS was their choice (turn 1) but now says brother's"
    prior = UserView(contradictions=[Contradiction(summary=summary, first_seen_turn=2)])
    _, view, new = await UserModeler(_factory(mock)).run(_input(prior))
    assert new == [] and len(view.contradictions) == 1


@pytest.mark.asyncio
async def test_fallback_returns_prior_view() -> None:
    mock = MockLLMClient()
    mock.queue("x")
    mock.queue("y")
    prior = UserView(facts={"age": 17})
    result, view, new = await UserModeler(_factory(mock)).run(_input(prior))
    assert result.fallback_reason == "retry_exhausted"
    assert view == prior and new == []


@pytest.mark.asyncio
async def test_audit_sorted_and_capped() -> None:
    mock = MockLLMClient()
    findings = [
        {"dimension": "values_articulated", "priority": p, "suggested_question": f"q{p}"}
        for p in (7, 1, 4, 9, 2, 3)
    ]
    mock.queue(json.dumps({"findings": findings}))
    out = await UserModelerAudit(_factory(mock)).run(UserView())
    assert [f.priority for f in out] == [1, 2, 3, 4, 7]
    assert UserModelerAudit.is_due(0) and UserModelerAudit.is_due(20)
    assert not UserModelerAudit.is_due(3)


def test_merge_keeps_at_most_one_new_contradiction() -> None:
    from career_coach.agents.user_modeler import UserModelerOutput, merge_view
    from career_coach.models.cognition import CompletenessVector, Contradiction, UserView

    out = UserModelerOutput(
        completeness=CompletenessVector(),
        new_contradictions=[
            Contradiction(summary="a", first_seen_turn=1),
            Contradiction(summary="b", first_seen_turn=1),
        ],
    )
    view = merge_view(UserView(), out, turn_index=1)
    assert [c.summary for c in view.contradictions] == ["a"]
