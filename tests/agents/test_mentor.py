"""Mentor: nothing is recommended before we know the person; code enforces it."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from uuid import uuid4

from career_coach.agents.mentor import Mentor, check
from career_coach.kb.career_map import load_career_map, sample_career_map
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.agent_io import Citation, Finding
from career_coach.models.mentor import Direction, MentorDraft, MentorInput, Portrait, Question
from career_coach.models.user_model import TurnSummary

_KNOWN = Portrait(
    situation=["19, waiting tables"],
    absorbs=["built a tips app"],
    good_at=["calming new waiters"],
    drains=["standing all day"],
)
_OPENED = "There is **UX research**, then **teaching**, then **your own app studio**."
_DIRECTIONS = [
    Direction(name="UX research"),
    Direction(name="teaching"),
    Direction(name="your own app studio", kind="own"),
    Direction(name="fairground ride design", kind="rare"),
]
_QUESTION = Question(
    asks="What did you build?", missing="enjoys", if_one="towards making", if_other="towards people"
)
_FINDING = Finding(
    claim="Editors start on about 200,000 a month.",
    confidence=0.6,
    citations=[Citation(url="https://example.com/pay", title="Pay")],
)


def _input(**kw: Any) -> MentorInput:
    return MentorInput(**{"user_message": "what should I do?", **kw})


def _draft(reply: str = "What did you build?", **kw: Any) -> str:
    return json.dumps(
        {"portrait": {}, "kind": "talk", "reply": reply, "question": _QUESTION.model_dump(), **kw}
    )


def _turns(n: int) -> list[TurnSummary]:
    return [TurnSummary(turn_id=uuid4(), turn_index=i, user_message="hm") for i in range(n)]


def test_knowing_enough_needs_them_not_our_hunches() -> None:
    assert _KNOWN.missing() == []
    assert _KNOWN.model_copy(update={"drains": []}).missing() == ["what they want to avoid"]
    guesses = Portrait(situation=["19"], absorbs=["apps"], hunches=["likes order", "is shy"])
    assert len(guesses.missing()) == 2


def test_directions_are_refused_until_we_know_the_person() -> None:
    early = MentorDraft(
        kind="open", reply=_OPENED, asked_with="What should I do", directions=_DIRECTIONS
    )
    assert "too_early" in check(early, _input())
    assert "too_early" in check(early.model_copy(update={"kind": "talk"}), _input())
    assert check(early.model_copy(update={"portrait": _KNOWN}), _input()) == {}


def test_directions_are_wide() -> None:
    opened = MentorDraft(
        kind="open",
        reply=_OPENED,
        asked_with="What should I do",
        portrait=_KNOWN,
        directions=_DIRECTIONS,
    )
    assert check(opened, _input()) == {}
    no_own = [d for d in _DIRECTIONS if d.kind != "own"]
    assert "narrow" in check(opened.model_copy(update={"directions": no_own}), _input())


def test_nobody_is_questioned_forever() -> None:
    opened = MentorDraft(
        kind="open", reply=_OPENED, asked_with="What should I do", directions=_DIRECTIONS
    )
    assert check(opened.model_copy(update={"insisted": True}), _input()) == {}
    assert check(opened, _input(recent_turns=_turns(6))) == {}


def test_a_question_must_lead_somewhere() -> None:
    asked = MentorDraft(reply="What did you build?", question=_QUESTION)
    assert check(asked, _input()) == {}
    assert "idle_question" in check(asked.model_copy(update={"question": None}), _input())
    same = _QUESTION.model_copy(update={"if_other": "Towards making"})
    assert "idle_question" in check(asked.model_copy(update={"question": same}), _input())
    filler = asked.model_copy(update={"reply": "Nice. Can you tell me more?"})
    assert "idle_question" in check(filler, _input())
    assert "enough_known" in check(asked.model_copy(update={"portrait": _KNOWN}), _input())


def test_a_question_without_reasons_is_no_question() -> None:
    draft = MentorDraft.model_validate({"reply": "Why?", "question": {"asks": "Why?"}})
    assert draft.question is None


def test_going_deep_needs_looking_up() -> None:
    assert "not_looked_up" in check(MentorDraft(kind="deep", reply="You edit."), _input())


def test_figures_need_a_source_unless_they_are_theirs() -> None:
    draft = MentorDraft(kind="talk", reply="The startup pays £34,000.")
    assert "unsupported_fact" in check(draft, _input())
    assert check(draft, _input(user_message="audit 30k or startup 34k?")) == {}


async def test_a_figure_the_page_does_not_have_is_cut(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    wrong = _draft("It suits you. Editors start on ₦900,000 [1].", question=None)
    mock_llm.queue(wrong, wrong)
    out = await Mentor(factory).run(_input(findings=[_FINDING]))
    assert "900,000" not in out.response_text
    assert out.response_text.startswith("It suits you.")
    assert "couldn't confirm" in out.response_text
    assert out.citations


def test_ideas_wait_until_they_ask() -> None:
    opened = MentorDraft(
        kind="open",
        reply=_OPENED,
        portrait=_KNOWN,
        directions=_DIRECTIONS,
        asked_with="What should I do?",
    )
    assert check(opened, _input()) == {}
    assert "not_asked" in check(opened, _input(user_message="my brother is a lawyer"))


def test_a_fourth_question_in_a_row_is_an_interview() -> None:
    asked = MentorDraft(reply="What did you build?", question=_QUESTION)
    turns = [t.model_copy(update={"assistant_message": "Why?"}) for t in _turns(3)]
    assert "interrogation" in check(asked, _input(recent_turns=turns))
    turns[-1].assistant_message = "You like order."
    assert check(asked, _input(recent_turns=turns)) == {}


def test_an_offer_must_be_one_we_can_keep() -> None:
    offer = _QUESTION.model_copy(update={"missing": "offer"})
    draft = MentorDraft(reply="Want to see a few directions?", question=offer)
    assert "hollow_offer" in check(draft, _input())
    assert check(draft.model_copy(update={"portrait": _KNOWN}), _input()) == {}


async def test_an_early_list_is_sent_back(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(_draft(_OPENED, kind="open", asked_with="what should I do"), _draft())
    out = await Mentor(factory).run(_input())
    assert out.response_text == "What did you build?"
    assert "without knowing" in mock_llm.calls[1].messages[1].content


async def test_portrait_survives_a_broken_reply(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue("nonsense", "still nonsense")
    out = await Mentor(factory).run(_input(portrait=_KNOWN))
    assert out.portrait == _KNOWN
    assert out.response_text


async def test_an_empty_reply_never_reaches_them(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue(_draft(""), _draft(""))
    assert (await Mentor(factory).run(_input())).response_text


async def test_sources_are_attached(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(_draft("Editors start near ₦200,000 [1].", search=["again"], question=None))
    out = await Mentor(factory).run(_input(findings=[_FINDING]))
    assert [c.url for c in out.citations] == ["https://example.com/pay"]
    assert out.search == []


def test_the_map_is_wide_and_every_reply_sees_a_different_part() -> None:
    fields = load_career_map()
    for name, routes in fields.items():
        assert {"own", "solo"} & {r.kind for r in routes}, name
    assert sample_career_map() != sample_career_map()


def test_the_page_opens_with_the_line_the_model_thinks_it_said(factory: LLMFactory) -> None:
    page = Path(__file__).resolve().parents[2] / "frontend" / "index.html"
    assert json.dumps(Mentor(factory).opening()) in page.read_text()
