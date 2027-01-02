"""The map's turn: what is sent first, what is saved, and what happens in a crisis."""

from __future__ import annotations

import json
from collections.abc import Callable
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from career_coach.atlas.models import Branch, CareerMap
from career_coach.atlas.pipeline import AtlasPipeline
from career_coach.atlas.repo import SavedAtlas
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.memory.episodic import Session
from career_coach.models.mentor import AddedNotes
from career_coach.pipeline.progress import ProgressEvent

USER = uuid4()
_SAID = "i fix old radios"
_REASON = {"name": "Dead things live", "reading": "r", "standing": "said", "quotes": [_SAID]}
_BRANCH = {"name": "Restorer", "kind": "job", "fit": 3, "why": "w"}
_PASS = json.dumps({"action": "pass"})


@pytest.fixture
def pipeline(llm: tuple[LLMFactory, MockLLMClient]) -> AtlasPipeline:
    p = AtlasPipeline(llm[0], web=AsyncMock())
    p._episodic = AsyncMock()
    p._episodic.create_session.return_value = Session(uuid4(), USER, None)
    p._episodic.get_recent.return_value = []
    p._episodic.save_turn.return_value = uuid4()
    repo = AsyncMock()
    repo.load.return_value = SavedAtlas()
    repo.is_test.return_value = False
    drawn = CareerMap()

    async def grow(_user: object, edits: list, said: str, *, whisper: str = "") -> CareerMap:  # type: ignore[type-arg]
        nonlocal drawn
        drawn = drawn.apply_all(edits, said)
        return drawn

    async def change(_user: object, how: Callable[[CareerMap], CareerMap]) -> CareerMap:
        nonlocal drawn
        drawn = how(drawn if drawn != CareerMap() else repo.load.return_value.map)
        return drawn

    repo.grow.side_effect = grow
    repo.change.side_effect = change
    p._repo = repo
    p._graph = AsyncMock()
    p._graph.related.return_value = []
    return p


async def test_the_reply_goes_out_before_the_map_grows(
    llm: tuple[LLMFactory, MockLLMClient], pipeline: AtlasPipeline
) -> None:
    llm[1].queue(
        json.dumps({"edits": {"reasons": [_REASON]}, "explore": "repair", "reply": "Nice."}),
        _PASS,
        json.dumps({"edits": {"branches": [_BRANCH]}}),
        json.dumps({"verdicts": [], "whisper": "Ask about the cable."}),
    )
    seen: list[ProgressEvent] = []
    result = await pipeline.process_turn(USER, _SAID, on_progress=seen.append)
    early = next(e for e in seen if e.step == "reply").detail
    assert early["response"] == result.response == "Nice."
    assert not early["map"]["branches"]
    assert list(result.portrait["branches"]) == ["restorer"]
    grown = pipeline._repo.grow.await_args_list[-1]  # type: ignore[attr-defined]
    assert grown.kwargs["whisper"] == "Ask about the cable."
    await pipeline.drain_background()
    offered = pipeline._graph.offer.await_args.args[0]  # type: ignore[attr-defined]
    assert [(o.name, o.tags) for o in offered] == [("Restorer", [])]


async def test_invented_people_teach_the_shared_graph_nothing(
    llm: tuple[LLMFactory, MockLLMClient], pipeline: AtlasPipeline
) -> None:
    pipeline._repo.is_test.return_value = True  # type: ignore[attr-defined]
    llm[1].queue(
        json.dumps({"edits": {"reasons": [_REASON]}, "explore": "repair", "reply": "Nice."}),
        _PASS,
        json.dumps({"edits": {"branches": [_BRANCH]}}),
        json.dumps({"verdicts": []}),
    )
    result = await pipeline.process_turn(USER, _SAID)
    await pipeline.drain_background()
    assert list(result.portrait["branches"]) == ["restorer"]
    pipeline._graph.offer.assert_not_awaited()  # type: ignore[attr-defined]


async def test_a_crisis_gets_the_safety_message_and_no_branches(
    llm: tuple[LLMFactory, MockLLMClient], pipeline: AtlasPipeline
) -> None:
    block = {"action": "block", "event_type": "unsafe", "scripted_override": "Call 116 123."}
    llm[1].queue(
        json.dumps({"edits": {"reasons": [_REASON]}, "explore": "x", "reply": "Hm."}),
        json.dumps(block),
    )
    result = await pipeline.process_turn(USER, "i want to end my life")
    assert "116 123" in result.response
    assert not result.portrait["branches"] and not result.portrait["reasons"]


async def test_a_map_that_cannot_grow_does_not_lose_the_reply(
    llm: tuple[LLMFactory, MockLLMClient], pipeline: AtlasPipeline
) -> None:
    llm[1].queue(json.dumps({"explore": "x", "reply": "Nice."}), _PASS)
    pipeline._system.grow = AsyncMock(side_effect=RuntimeError("down"))  # type: ignore[method-assign]
    assert (await pipeline.process_turn(USER, _SAID)).response == "Nice."


async def test_a_double_click_grows_open_branches_in_one_call(
    llm: tuple[LLMFactory, MockLLMClient], pipeline: AtlasPipeline
) -> None:
    start = CareerMap(branches={"repair": Branch(name="Repair", kind="area")})
    pipeline._repo.load.return_value = SavedAtlas(map=start, session_id=uuid4())  # type: ignore[attr-defined]
    llm[1].queue(json.dumps({"branches": [{"name": "Clock repair", "kind": "job"}]}))
    grown = await pipeline.branch(USER, "b:repair", 0.9, me=False)
    assert grown.branches["clock-repair"].parent == "Repair"
    assert "Go wide" in str(llm[1].calls[0])
    llm[1].queue(json.dumps({"offers": [{"name": "Your own hours", "reading": "You r."}]}))
    asked = await pipeline.branch(USER, "h:push", 0.1, me=True)
    assert asked.offers["your-own-hours"].side == "push"
    assert await pipeline.branch(USER, "b:gone", 0.5, me=False) == start
    assert len(llm[1].calls) == 2


async def test_a_cv_is_on_the_map_before_the_reply(
    llm: tuple[LLMFactory, MockLLMClient], pipeline: AtlasPipeline
) -> None:
    pipeline._repo.load.return_value = SavedAtlas(map=CareerMap(facts=["Lives in Porto"]))  # type: ignore[attr-defined]
    llm[1].queue(
        json.dumps({"reply": "You ran the rota.", "edits": {"facts": ["Ran rotas"]}}), _PASS
    )
    added = AddedNotes(
        kind="cv", notes=["Ran a rota for 12"], labels=["Ran a café rota", "lives in Porto"]
    )
    seen: list[ProgressEvent] = []
    result = await pipeline.process_added(USER, added, "RAW", on_progress=seen.append)
    steps = [e.step for e in seen]
    assert steps.index("map") < steps.index("reply")
    early = next(e for e in seen if e.step == "map").detail
    assert early["map"]["facts"] == ["Lives in Porto", "Ran a café rota"]
    assert result.portrait["facts"] == ["Ran a café rota"]  # said once, not again by the mentor


async def test_a_map_answer_that_is_cut_off_still_grows_the_map(
    llm: tuple[LLMFactory, MockLLMClient], pipeline: AtlasPipeline
) -> None:
    whole = json.dumps({"edits": {"branches": [_BRANCH, _BRANCH | {"name": "Luthier"}]}})
    llm[1].queue(
        json.dumps({"explore": "repair", "reply": "Nice."}),
        _PASS,
        whole[: whole.index("Luthier") + 3],
        json.dumps({"verdicts": []}),
    )
    result = await pipeline.process_turn(USER, _SAID)
    assert list(result.portrait["branches"]) == ["restorer"]
    assert not llm[1].responses  # no second attempt at the whole answer
