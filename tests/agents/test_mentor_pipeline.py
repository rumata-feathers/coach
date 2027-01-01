"""The mentor's turn: what is looked up, checked, blocked and saved."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.memory.episodic import Session
from career_coach.models.mentor import AddedNotes
from career_coach.pipeline.mentor import MentorPipeline
from career_coach.web.client import SearchResult

USER = uuid4()
_PORTRAIT = {"situation": ["18, Lagos"], "absorbs": ["cutting clips"]}

_QUESTION = {
    "asks": "What were you cutting?",
    "missing": "enjoys",
    "if_one": "towards editing",
    "if_other": "towards people",
}


def _reply(text: str = "What were you cutting?", **kw: object) -> str:
    return json.dumps(
        {"portrait": _PORTRAIT, "kind": "talk", "reply": text, "question": _QUESTION, **kw}
    )


_PASS = json.dumps({"action": "pass"})
_CRITIC_PASS = json.dumps({"verdict": "pass", "failure_modes": [], "specific_complaints": []})


@pytest.fixture(autouse=True)
def links(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """No page is missing unless a test says so, and nothing touches the network."""
    check = AsyncMock(return_value=set())
    monkeypatch.setattr("career_coach.pipeline.mentor.gone", check)
    return check


async def test_a_missing_page_is_never_a_source(pipeline: MentorPipeline, links: AsyncMock) -> None:
    links.return_value = {"https://example.com/a"}
    assert await pipeline._look_up(["editor pay"]) == []


@pytest.fixture
def web() -> AsyncMock:
    client = AsyncMock()
    client.search.return_value = [
        SearchResult(url="https://example.com/a", title="Editor pay", snippet="200,000 a month")
    ]
    return client


@pytest.fixture
def pipeline(factory: LLMFactory, web: AsyncMock) -> MentorPipeline:
    p = MentorPipeline(factory, web=web)
    repo = AsyncMock()
    repo.create_session.return_value = Session(uuid4(), USER, None)
    repo.latest_portrait.return_value = None
    repo.get_recent.return_value = []
    repo.save_turn.return_value = uuid4()
    p._episodic = repo
    return p


async def test_a_talking_turn_is_saved_with_the_portrait(
    mock_llm: MockLLMClient, pipeline: MentorPipeline, web: AsyncMock
) -> None:
    mock_llm.queue(_reply(), _PASS)
    result = await pipeline.process_turn(USER, "i cut church videos")
    assert result.response == "What were you cutting?"
    assert result.portrait["absorbs"] == ["cutting clips"]
    web.search.assert_not_awaited()
    saved = pipeline._episodic.save_turn.await_args.kwargs  # type: ignore[attr-defined]
    assert saved["flow_used"] == "mentor"
    assert saved["intent_packet"]["portrait"]["situation"] == ["18, Lagos"]


async def test_facts_are_looked_up_and_cited(
    mock_llm: MockLLMClient, pipeline: MentorPipeline, web: AsyncMock
) -> None:
    mock_llm.queue(
        _reply("", search=["video editor pay Lagos 2027"]),
        _reply("About ₦200,000 a month [1].", kind="deep"),
        _PASS,
        _CRITIC_PASS,
    )
    result = await pipeline.process_turn(USER, "what does it pay?")
    web.search.assert_awaited_once()
    assert [c["url"] for c in result.citations] == ["https://example.com/a"]


async def test_a_failed_search_does_not_lose_the_reply(
    mock_llm: MockLLMClient, pipeline: MentorPipeline, web: AsyncMock
) -> None:
    web.search.side_effect = RuntimeError("down")
    mock_llm.queue(_reply("", search=["x"]), _reply("I couldn't check."), _PASS, _CRITIC_PASS)
    result = await pipeline.process_turn(USER, "what does it pay?")
    assert result.response == "I couldn't check."


async def test_a_crisis_gets_the_safety_message(
    mock_llm: MockLLMClient, pipeline: MentorPipeline
) -> None:
    block = {"action": "block", "event_type": "unsafe", "scripted_override": "Please call 116 123."}
    mock_llm.queue(_reply(), json.dumps(block))
    result = await pipeline.process_turn(USER, "i want to end my life")
    assert result.response.startswith("I'm not able to continue")
    assert "116 123" in result.response


async def test_someone_elses_session_is_not_opened(
    mock_llm: MockLLMClient, pipeline: MentorPipeline
) -> None:
    pipeline._episodic.get_session.return_value = Session(uuid4(), uuid4(), None)  # type: ignore[attr-defined]
    mock_llm.queue(_reply(), _PASS)
    await pipeline.process_turn(USER, "hi", uuid4())
    pipeline._episodic.create_session.assert_awaited_once()  # type: ignore[attr-defined]


async def test_an_idle_question_is_written_again(
    mock_llm: MockLLMClient, pipeline: MentorPipeline
) -> None:
    idle = json.dumps({"question": "Which app?", "asks_about": "story_detail"})
    mock_llm.queue(_reply("Which app?"), _PASS, idle, _reply("You notice timing.", question=None))
    result = await pipeline.process_turn(USER, "i cut church videos")
    assert result.response == "You notice timing."
    assert "Which app?" in mock_llm.calls[-1].messages[1].content


async def test_what_they_add_is_kept_as_notes(
    mock_llm: MockLLMClient, pipeline: MentorPipeline
) -> None:
    pipeline._episodic.latest_portrait.return_value = {"added": ["plays chess"]}  # type: ignore[attr-defined]
    mock_llm.queue(_reply("You left the rota out."), _PASS, "{}")
    added = AddedNotes(kind="cv", notes=["ran the rota"])
    result = await pipeline.process_added(USER, added, "RAW TEXT OF THE CV")
    assert result.portrait["added"] == ["plays chess", "ran the rota"]
    saved = pipeline._episodic.save_turn.call_args.kwargs  # type: ignore[attr-defined]
    assert saved["user_message"] == "I've added my CV."
    assert "RAW TEXT" not in str(saved)
    assert "RAW TEXT" in mock_llm.calls[1].messages[0].content  # the safety check reads it


async def test_they_can_ask_us_to_forget_it(
    mock_llm: MockLLMClient, pipeline: MentorPipeline
) -> None:
    pipeline._episodic.latest_portrait.return_value = {"added": ["ran the rota"]}  # type: ignore[attr-defined]
    mock_llm.queue(_reply("Done.", question=None, forget_added=True), _PASS, "{}")
    result = await pipeline.process_turn(USER, "forget my cv")
    assert result.portrait["added"] == []
