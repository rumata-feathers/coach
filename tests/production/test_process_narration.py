"""Regressions found by chatting with the live coach on 2027-01-01."""

from __future__ import annotations

import json
from uuid import uuid4

import pytest
import yaml

from career_coach.agents.coach import _parse_coach_output
from career_coach.agents.devils_advocate import _NO_REVIEW
from career_coach.llm.factory import DEFAULT_CONFIG_PATH
from career_coach.models.cognition import OpenQuestion, UserView
from career_coach.production.prechecks import run_prechecks


@pytest.mark.parametrize(
    "text",
    [
        "I ran a devil's-advocate pass over this advice and it held up.",
        "I did pressure-test this against the strongest counterargument.",
        "I stress-tested this and it held up.",
        "Your profile flags a preference for practical guidance.",
        "No research came back for this question.",
        "The Coach's reframe is the one to hold onto.",
    ],
)
def test_process_narration_is_rejected(text: str) -> None:
    assert not run_prechecks(text).passed


@pytest.mark.parametrize(
    "text",
    [
        "Civil engineers stress-test bridges before they open.",
        "Your LinkedIn profile shows your projects first.",
        "Research came first for you, then teaching.",
    ],
)
def test_ordinary_sentences_pass(text: str) -> None:
    assert run_prechecks(text).passed


def test_failed_review_is_not_presented_as_agreement() -> None:
    assert _NO_REVIEW.reviewed is False


def test_question_already_asked_is_dropped_even_when_reworded_slightly() -> None:
    asked = (
        "Some answer.\n\nWhat has changed today that made you ask whether you should apply "
        "to medicine—is there a deadline, a conversation, or a result?"
    )
    view = UserView(
        open_questions_queue=[
            OpenQuestion(
                question="What changed today that made you ask whether you should apply to "
                "medicine, is there a deadline, a conversation or a result?",
            ),
            OpenQuestion(question="What do you lose track of time doing?"),
        ]
    )
    kept = view.without_asked([asked, ""]).open_questions_queue
    assert [q.question for q in kept] == ["What do you lose track of time doing?"]


def test_reply_survives_a_hypothesis_cited_by_its_text() -> None:
    good = uuid4()
    out = _parse_coach_output(
        json.dumps(
            {
                "response_text": "hi",
                "referenced_hypotheses": ["He wants practical help", str(good)],
            }
        )
    )
    assert out.referenced_hypotheses == [good]


def test_no_agent_relies_on_the_ignored_thinking_flag() -> None:
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    for name, cfg in config.items():
        assert "chat_template_kwargs" not in (cfg.get("extra_body") or {}), name
