"""Deterministic producer pre-checks (SPEC_v2 §6)."""

from __future__ import annotations

import pytest

from career_coach.production.prechecks import run_prechecks


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("You said you loved the lab. What drew you there?", []),
        ("What would you consider a good day?", []),
        ("Is it the people? Or the work?", ["multiple_questions"]),
        ("You should apply to MIT. What do you think?", ["premature_advice"]),
        ("I'd recommend a gap year.", ["premature_advice"]),
        ("That makes sense. Consider computer science.", ["premature_advice"]),
        ("Try to talk to your parents first.", ["premature_advice"]),
        ("The coach suggests law school.", ["committee_voice"]),
        ("The devil's advocate raises a fair point.", ["committee_voice"]),
        ("Let me play devil's advocate for a second.", []),
        ("Our team looked at this.", ["committee_voice"]),
        ("Your coach at school was right.", []),
    ],
)
def test_elicit_prechecks(text: str, expected: list[str]) -> None:
    assert run_prechecks(text, max_questions=1, ban_advice=True).failures == expected


def test_advice_allowed_when_not_banned() -> None:
    assert run_prechecks("You should apply.", max_questions=None).passed


def test_feedback_lists_each_failure() -> None:
    result = run_prechecks(
        "You should go? Why? The researcher found X.", max_questions=1, ban_advice=True
    )
    assert result.failures == ["multiple_questions", "premature_advice", "committee_voice"]
    assert len(result.feedback.splitlines()) == 3
