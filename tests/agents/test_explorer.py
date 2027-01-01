"""Explorer: shape, length and sourcing rules are enforced in code."""

from __future__ import annotations

import json
from typing import Any
from uuid import uuid4

import pytest

from career_coach.agents.explorer import Explorer, fit_to_level
from career_coach.agents.researcher import _parse_brief
from career_coach.jobs.distillation import _parse_response
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.models.agent_io import Citation, Finding, ResearchBrief
from career_coach.models.explorer import (
    LEVEL_RULES,
    ExploreLevel,
    ExploreOption,
    ExplorerDraft,
    ExplorerInput,
)
from career_coach.models.intent import IntentPacket
from career_coach.models.user_model import TurnSummary

_BRIEF = ResearchBrief(
    question="q",
    findings=[
        Finding(
            claim="Juniors start on about 50k.",
            confidence=0.8,
            citations=[Citation(url=f"https://example.com/{i}", title=f"Page {i}")],
        )
        for i in (1, 2, 3)
    ],
)


def _input(level: ExploreLevel = "field", **kw: Any) -> ExplorerInput:
    return ExplorerInput(
        level=level, path=["Finance"], user_message="finance?", specific_ask="finance", **kw
    )


def _draft(n: int = 5, line: str = "What you do.", **kw: Any) -> str:
    kinds = ["own", "rare", *["usual"] * n]
    options = [{"name": f"Branch {i}", "line": line, "kind": kinds[i]} for i in range(n)]
    return json.dumps({"lead": "Finance is wide.", "options": options, "question": "", **kw})


@pytest.mark.parametrize("level", list(LEVEL_RULES))
def test_no_draft_can_exceed_its_level(level: ExploreLevel) -> None:
    wordy = ExplorerDraft(
        lead="One short sentence. " * 60,
        points=[{"label": f"P{i}", "text": "word " * 30} for i in range(9)],  # type: ignore[misc]
        options=[
            ExploreOption(
                name=f"O{i}",
                line="Short. " + "long " * 40,
                kind="own" if i == 10 else "rare" if i == 11 else "usual",
            )
            for i in range(12)
        ],
    )
    data = _input(level)
    fitted = fit_to_level(wordy, data)
    assert len(fitted.options) <= LEVEL_RULES[level].max_options
    assert Explorer.check(data, fitted, has_sources=False).failures == []


async def test_short_draft_passes_first_time(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(_draft())
    out = await Explorer(factory).run(_input())
    assert out.retry_count == 0
    assert len(out.options) == 5


async def test_too_few_options_is_sent_back(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(_draft(1), _draft(5))
    out = await Explorer(factory).run(_input())
    assert out.retry_count == 1
    assert "too_few_options" in mock_llm.calls[1].messages[1].content
    assert len(out.options) == 5


async def test_a_list_without_own_or_rare_work_is_sent_back(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    plain = json.dumps(
        {"lead": "Wide.", "options": [{"name": f"B{i}", "line": "x"} for i in range(5)]}
    )
    mock_llm.queue(plain, _draft())
    out = await Explorer(factory).run(_input())
    sent = mock_llm.calls[1].messages[1].content
    assert "missing_own" in sent and "missing_rare" in sent
    assert {"own", "rare"} <= {o.kind for o in out.options}


def test_an_unknown_kind_does_not_fail_the_reply() -> None:
    assert ExploreOption.model_validate({"name": "A", "kind": "startup"}).kind == "usual"


async def test_repeated_question_is_dropped(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    asked = "Would you rather work with people or numbers?"
    mock_llm.queue(_draft(question=asked), _draft(question=asked))
    turn = TurnSummary(turn_id=uuid4(), turn_index=0, assistant_message=f"A list.\n\n{asked}")
    out = await Explorer(factory).run(_input(recent_turns=[turn]))
    assert "?" not in out.response_text


async def test_sources_are_renumbered_and_bad_ones_removed(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue(
        json.dumps(
            {
                "lead": "You price things.",
                "points": [
                    {"label": "Pay", "text": "About £50k [3]."},
                    {"label": "Getting in", "text": "A maths degree [9] [1]."},
                ],
                "options": [{"name": "How to apply"}, {"name": "Optiver"}],
            }
        )
    )
    out = await Explorer(factory).run(_input("role", research=_BRIEF))
    assert "About £50k [1]." in out.response_text
    assert "A maths degree [2]." in out.response_text
    assert [c.url for c in out.citations] == ["https://example.com/3", "https://example.com/1"]
    # Next steps at this depth are buttons, not more text.
    assert "How to apply" not in out.response_text


def test_money_or_a_date_needs_a_source_once_researched() -> None:
    draft = ExplorerDraft.model_validate_json(_draft(line="Pays £90k."))
    checked = Explorer.check(_input(research=_BRIEF), draft, has_sources=True)
    assert "uncited_fact" in checked.failures


async def test_two_bad_answers_give_an_honest_fallback(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue("nope", "still nope")
    out = await Explorer(factory).run(_input())
    assert "Finance" in out.response_text
    assert out.fallback_reason == "retry_exhausted"


def _intent(**kw: Any) -> IntentPacket:
    return IntentPacket(
        session_theory="t",
        turn_intent="explore",
        specific_ask="a",
        emotional_tenor="calm",
        clarity_score=0.9,
        **kw,
    )


def test_bad_paths_never_fail_the_turn() -> None:
    assert _intent(topic_level="field").topic_level == "none"
    assert _intent(topic_level="market", topic_path=["x"]).topic_path == []
    assert _intent(topic_level="role", topic_path=["A", None, "a", " B "]).topic_path == ["A", "B"]


def test_researcher_accepts_a_renamed_claim() -> None:
    raw = {"findings": [{"finding": "Applications close in May.", "confidence": 0.5}]}
    raw["findings"][0]["citations"] = [{"url": "https://example.com"}]  # type: ignore[assignment]
    assert _parse_brief(json.dumps(raw), "q").findings[0].claim == "Applications close in May."


def test_distillation_ignores_text_after_the_object() -> None:
    assert _parse_response('```json\n{"matches": []}\n```\n{"extra": 1}') == {"matches": []}
