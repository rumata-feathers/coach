"""Career-tree turns through :class:`TurnPipeline` (docs/explorer.md)."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock
from uuid import uuid4

from career_coach.llm.mock import MockLLMClient
from career_coach.models.agent_io import Citation, Finding, ResearchBrief
from career_coach.models.user_model import TurnSummary
from career_coach.pipeline.progress import ProgressEvent
from career_coach.pipeline.turn import TurnPipeline
from tests.pipeline.test_cognition_routing import (
    _CRITIC_PASS,
    _SUPERVISOR_PASS,
    USER_ID,
    _coach_json,
    _drain,
    _intent_json,
    _modeler_json,
    _theory_json,
    setup,
)

__all__ = ["setup"]  # the shared fixture

Setup = tuple[MockLLMClient, TurnPipeline, AsyncMock]

_FIELD = json.dumps(
    {
        "lead": "Finance is about moving and pricing money.",
        "options": [
            {"name": n, "line": "What you do there.", "kind": k}
            for n, k in (
                ("Trading", "usual"),
                ("Banking", "usual"),
                ("Insurance", "usual"),
                ("Your own bookkeeping firm", "own"),
                ("Loss adjusting", "rare"),
            )
        ],
        "question": "Which sounds closest?",
    }
)
_MEET = json.dumps(
    {
        "lead": "Finance is wide, and what fits depends on where you are.",
        "options": [
            {"name": n, "line": "Right now."}
            for n in ("At school", "At university", "Working", "Between things")
        ],
        "question": "Where are you now?",
    }
)
_STAGE = {"life_stage": "second year at university"}
_APPLY = json.dumps(
    {
        "lead": "It is open until 1 February 2027 [1].",
        "points": [{"label": "This week", "text": "Fill in the form on their page [1]."}],
        "options": [],
        "question": "",
    }
)
_CRITIC_REJECT = json.dumps(
    {
        "verdict": "reject",
        "failure_modes": ["false_confidence"],
        "specific_complaints": ["The date is not in the findings."],
        "suggested_fix": "Remove it.",
    }
)


def _researcher(pipeline: TurnPipeline) -> AsyncMock:
    fake = AsyncMock()
    fake.run.return_value = ResearchBrief(
        question="q",
        findings=[
            Finding(
                claim="Applications close on 1 February 2027.",
                confidence=0.9,
                citations=[Citation(url="https://example.com/job", title="Job page")],
            )
        ],
    )
    pipeline._researcher = fake
    return fake


async def test_overview_skips_cognition_and_research(setup: Setup) -> None:
    mock, pipeline, repo = setup
    researcher = _researcher(pipeline)
    mock.queue(
        _intent_json(topic_level="field", topic_path=["Finance"], **_STAGE),
        _FIELD,
        _SUPERVISOR_PASS,
    )
    events: list[ProgressEvent] = []
    result = await pipeline.process_turn(USER_ID, "what about finance?", on_progress=events.append)
    await _drain(pipeline)

    assert result.path == ["Finance"]
    assert [o["name"] for o in result.options][:2] == ["Trading", "Banking"]
    assert result.more
    assert "- **Trading:** What you do there." in result.response
    assert result.citations == []
    researcher.run.assert_not_awaited()
    steps = {e.step for e in events}
    assert "cognition" not in steps and "critic" not in steps
    directive = repo.save_directive.await_args.args[1]
    assert (directive.move, directive.rule) == ("landscape_map", "explore_field")
    assert repo.link_turn.await_args.kwargs["producer_used"] == "explorer"


async def test_a_stranger_is_asked_who_they_are_before_any_list(setup: Setup) -> None:
    mock, pipeline, _ = setup
    mock.queue(
        _intent_json(topic_level="field", topic_path=["Finance"], country="Israel"),
        _MEET,
        _SUPERVISOR_PASS,
    )
    result = await pipeline.process_turn(USER_ID, "What is there in finance?")
    await _drain(pipeline)
    assert next(o["name"] for o in result.options) == "At school"
    assert result.path == ["Finance"]
    assert not result.more
    saved = pipeline._episodic.save_turn.await_args.kwargs  # type: ignore[attr-defined]
    assert saved["flow_used"] == "meet"


async def test_the_answer_to_who_they_are_leads_back_to_the_list(setup: Setup) -> None:
    mock, pipeline, _ = setup
    pipeline._episodic.get_recent.return_value = [  # type: ignore[attr-defined]
        TurnSummary(
            turn_id=uuid4(), turn_index=0, user_message="x", topic_path=["Finance"], flow="meet"
        )
    ]
    mock.queue(_intent_json(topic_level="field", topic_path=["Finance"]), _FIELD, _SUPERVISOR_PASS)
    result = await pipeline.process_turn(USER_ID, "At school")
    await _drain(pipeline)
    assert "go back to what they had asked for" in mock.calls[0].messages[0].content
    assert result.options[0]["name"] == "Trading"


async def test_asking_for_pay_looks_it_up_even_in_an_overview(setup: Setup) -> None:
    mock, pipeline, _ = setup
    researcher = _researcher(pipeline)
    mock.queue(
        _intent_json(topic_level="field", topic_path=["Finance"], needs_facts=True),
        _FIELD,
        _CRITIC_PASS,
        _SUPERVISOR_PASS,
    )
    await pipeline.process_turn(USER_ID, "what does finance pay?")
    await _drain(pipeline)
    researcher.run.assert_awaited_once()


async def test_application_is_researched_cited_and_criticised(setup: Setup) -> None:
    mock, pipeline, _ = setup
    researcher = _researcher(pipeline)
    mock.queue(
        _intent_json(topic_level="apply", topic_path=["Finance", "Trading", "Optiver internship"]),
        _APPLY,
        _CRITIC_REJECT,
        _APPLY,
        _CRITIC_REJECT,
        _SUPERVISOR_PASS,
    )
    result = await pipeline.process_turn(USER_ID, "how do I apply?")
    await _drain(pipeline)

    researcher.run.assert_awaited_once()  # the redraft reuses the findings
    assert "Optiver internship" in researcher.run.await_args.args[0].question
    assert [c["url"] for c in result.citations] == ["https://example.com/job"]
    redraft = mock.calls[3].messages[1].content
    assert "The date is not in the findings." in redraft
    saved = pipeline._episodic.save_turn.await_args.kwargs  # type: ignore[attr-defined]
    assert saved["flow_used"] == "explore"


async def test_map_position_is_passed_back_to_the_understander(setup: Setup) -> None:
    mock, pipeline, _ = setup
    pipeline._episodic.get_recent.return_value = [  # type: ignore[attr-defined]
        TurnSummary(turn_id=uuid4(), turn_index=0, topic_path=["Finance", "Trading"]),
        TurnSummary(turn_id=uuid4(), turn_index=1, user_message="hm"),
    ]
    mock.queue(_intent_json(topic_level="field", topic_path=["Finance"]), _FIELD, _SUPERVISOR_PASS)
    await pipeline.process_turn(USER_ID, "back to finance")
    await _drain(pipeline)
    assert "Finance > Trading" in mock.calls[0].messages[0].content


async def test_third_question_in_a_row_becomes_an_answer(setup: Setup) -> None:
    mock, pipeline, _ = setup
    pipeline._episodic.get_recent.return_value = [  # type: ignore[attr-defined]
        TurnSummary(turn_id=uuid4(), turn_index=i, flow=f)
        for i, f in enumerate(["clarification", "elicit"])
    ]
    mock.queue(
        _intent_json(
            turn_intent="decide",
            clarity_score=0.2,
            needs_clarification=True,
            clarification_question="What do you value?",
        ),
        _theory_json(),
        _modeler_json(),
        _coach_json(),
        _CRITIC_PASS,
        _SUPERVISOR_PASS,
    )
    result = await pipeline.process_turn(USER_ID, "idk")
    await _drain(pipeline)
    assert not result.clarification_only
    assert result.response.startswith("Before advice")
