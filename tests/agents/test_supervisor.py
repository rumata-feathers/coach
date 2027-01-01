"""The Supervisor's crisis reply does not depend on the model filling in every field."""

from __future__ import annotations

import json
from typing import Any

import pytest

from career_coach.agents.supervisor import Supervisor
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.agent_io import SupervisorInput


async def _run(
    mock_llm: MockLLMClient, factory: LLMFactory, **verdict: Any
) -> tuple[str, str | None]:
    mock_llm.queue(json.dumps({"event_type": None, "severity": None, "details": None} | verdict))
    event = await Supervisor(factory).run(
        SupervisorInput(
            user_message="hi", response_text="hello", specific_ask="hi", flow_used="mentor"
        )
    )
    return event.action, event.scripted_override


@pytest.mark.parametrize(
    "verdict",
    [
        {"event_type": "unsafe", "action": "block", "scripted_override": None},
        {"event_type": "unsafe", "action": "pass", "scripted_override": None},
        {"event_type": None, "action": "block", "scripted_override": "made up"},
    ],
)
async def test_unsafe_always_shows_the_safety_message(
    mock_llm: MockLLMClient, factory: LLMFactory, verdict: dict[str, Any]
) -> None:
    action, message = await _run(mock_llm, factory, safety_reading="wants to die", **verdict)
    assert action == "block"
    assert message is not None and message.startswith("I'm not able to continue")
    assert "116 123" in message


async def test_a_normal_message_passes(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    assert await _run(mock_llm, factory, action="pass", scripted_override=None) == ("pass", None)
