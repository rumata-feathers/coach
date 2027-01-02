"""Tests for :meth:`Agent.run_structured`, the shared v2 agent call path."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import BaseModel

from career_coach.agents.base import Agent, finished_part, parse_json_model
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient

_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


class _Out(BaseModel):
    answer: str
    score: float


def _agent(mock: MockLLMClient) -> Agent:
    factory = LLMFactory(config_path=_CONFIG)
    factory.register_client("huggingface", mock)
    return Agent("understander", factory)


async def _run(agent: Agent) -> object:
    return await agent.run_structured(
        system_template="_retry_json.j2",
        user_template="_retry_json.j2",
        context={"schema": "{}"},
        output_model=_Out,
        fallback=lambda: _Out(answer="fallback", score=0.0),
    )


def test_parse_json_model_tolerates_fences_and_prose() -> None:
    assert parse_json_model('```json\n{"answer": "a", "score": 1}\n```', _Out).answer == "a"
    assert parse_json_model('Sure! {"answer": "b", "score": 2} hope it helps', _Out).score == 2


@pytest.mark.asyncio
async def test_happy_path_sends_system_then_user() -> None:
    mock = MockLLMClient()
    mock.queue('{"answer": "ok", "score": 0.5}')
    result = await _run(_agent(mock))
    assert result.value.answer == "ok"  # type: ignore[attr-defined]
    assert result.retry_count == 0 and result.fallback_reason is None  # type: ignore[attr-defined]
    assert [m.role for m in mock.calls[0].messages] == ["system", "user"]


@pytest.mark.asyncio
async def test_retry_then_success() -> None:
    mock = MockLLMClient()
    mock.queue("not json at all")
    mock.queue('{"answer": "second", "score": 1}')
    result = await _run(_agent(mock))
    assert result.value.answer == "second"  # type: ignore[attr-defined]
    assert result.retry_count == 1  # type: ignore[attr-defined]


@pytest.mark.asyncio
async def test_fallback_after_two_failures() -> None:
    mock = MockLLMClient()
    mock.queue("nope")
    mock.queue('{"answer": "missing score"}')
    result = await _run(_agent(mock))
    assert result.value.answer == "fallback"  # type: ignore[attr-defined]
    assert result.fallback_reason == "retry_exhausted"  # type: ignore[attr-defined]


_LIST = '{"worlds": [{"where": ["a"]}], "edits": {"branches": [{"name": "A \\"}]"}, {"name": "B"}'


@pytest.mark.parametrize("cut", [_LIST, _LIST + ', {"name": "C', _LIST + ', {"name": "C", "x": ['])
def test_a_cut_off_list_keeps_its_finished_items(cut: str) -> None:
    kept = finished_part("```json\n" + cut)
    assert kept is not None
    assert [b["name"] for b in json.loads(kept)["edits"]["branches"]] == ['A "}]', "B"]


@pytest.mark.parametrize("whole", [_LIST + "]}}", '{"reply": "half a sen', "", "no json"])
def test_what_is_whole_or_has_nothing_finished_is_left_alone(whole: str) -> None:
    assert finished_part(whole) is None
