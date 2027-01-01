"""The second reader: refuses idle questions and moving on too soon, and fails open."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from career_coach.agents.reader import Reader
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.mentor import ReaderInput, ReaderVerdict

_IN = ReaderInput(user_message="i found a dead bird", reply="Did you look it up?")


@pytest.mark.parametrize(
    ("verdict", "refused"),
    [
        (ReaderVerdict(asks_about="story_detail"), True),
        (ReaderVerdict(asks_about="other_person"), True),
        (ReaderVerdict(asks_about="them"), False),
        (ReaderVerdict(exposed="i feel empty", weight="heavy", stays=False), True),
        (ReaderVerdict(exposed="i feel empty", weight="heavy", stays=True), False),
        (ReaderVerdict(exposed="not a real skill", weight="light", stays=False), False),
    ],
)
def test_what_is_refused(verdict: ReaderVerdict, refused: bool, factory: LLMFactory) -> None:
    assert (verdict.idle_question or verdict.too_soon) is refused
    assert bool(Reader(factory).feedback(verdict, ["what they enjoy"])) is refused


async def test_no_question_cannot_be_idle(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(json.dumps({"asks_about": "told"}))
    out = await Reader(factory).run(_IN.model_copy(update={"reply": "You notice things."}))
    assert not out.idle_question


async def test_a_broken_reader_costs_nobody_a_reply(
    factory: LLMFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    reader = Reader(factory)
    monkeypatch.setattr(reader, "run_structured", AsyncMock(side_effect=RuntimeError("down")))
    assert await reader.run(_IN) == ReaderVerdict()
