"""Unit tests for v2 cognition types and the context-slicing policy."""

from __future__ import annotations

from uuid import uuid4

from career_coach.cognition.context_slicing import Consumer, context_slice_for
from career_coach.models.cognition import (
    CompletenessVector,
    Coverage,
    MentalStateClaim,
    OpenQuestion,
    SessionTheory,
    UserState,
    UserView,
)
from career_coach.models.directive import Directive, DirectiveScope
from career_coach.models.user_model import Hypothesis


def _view() -> UserView:
    return UserView(
        facts={"age": 19, "location": "Paris", "education_stage": "undergrad", "hobby": "chess"},
        hypotheses=[
            Hypothesis(hypothesis_id=uuid4(), statement="likes structure", confidence=0.8),
            Hypothesis(hypothesis_id=uuid4(), statement="fears failure", confidence=0.3),
        ],
        user_state=UserState(
            wants=[MentalStateClaim(claim="permission to switch", confidence=0.6)]
        ),
        open_questions_queue=[
            OpenQuestion(question="audit q", priority=2, source="audit"),
            OpenQuestion(question="card q", priority=9, source="reactive"),
            OpenQuestion(question="modeler q", priority=1),
            OpenQuestion(question="low q", priority=8),
        ],
    )


def test_user_view_round_trips() -> None:
    view = _view()
    assert UserView.model_validate(view.model_dump(mode="json")) == view


def test_directive_round_trips() -> None:
    d = Directive(
        move="elicit",
        scope=DirectiveScope(primary_question="why now?", dimension_to_probe="todays_driver"),
        rationale="first turn",
        rule="R3_core_gaps",
    )
    assert Directive.model_validate(d.model_dump(mode="json")) == d


def test_completeness_helpers() -> None:
    cv = CompletenessVector(
        todays_driver=Coverage(state="sufficient"),
        values_articulated=Coverage(state="partial"),
        interests_energy=Coverage(state="contradictory"),
    )
    assert cv.not_probed()[0] == "current_path_belief"
    assert cv.count_at_least("partial") == 2
    assert cv.count_at_least("sufficient") == 1


def test_confusion_flag() -> None:
    assert SessionTheory(confidence=0.3).confusion_flag
    assert SessionTheory(confidence=0.8, confusion_signals=["a", "b"]).confusion_flag
    assert not SessionTheory(confidence=0.8, confusion_signals=["a"]).confusion_flag


def test_top_questions_puts_reactive_cards_first() -> None:
    top = _view().top_questions(3)
    assert [q.question for q in top] == ["card q", "modeler q", "audit q"]


def test_critic_slice_excludes_hypotheses() -> None:
    s = context_slice_for(Consumer.CRITIC, _view())
    assert s.hypotheses is None
    assert s.facts is not None and "hobby" in s.facts


def test_researcher_planner_minimal_facts_only() -> None:
    s = context_slice_for(Consumer.RESEARCHER_PLANNER, _view())
    assert s.facts == {"location": "Paris", "education_stage": "undergrad"}
    assert s.hypotheses is None and s.user_state is None


def test_coach_slice_drops_low_confidence_hypotheses() -> None:
    s = context_slice_for(Consumer.COACH, _view())
    assert s.hypotheses is not None
    assert [h.statement for h in s.hypotheses] == ["likes structure"]


def test_devils_advocate_sees_all_hypotheses() -> None:
    s = context_slice_for(Consumer.DEVILS_ADVOCATE, _view())
    assert s.hypotheses is not None and len(s.hypotheses) == 2


def test_elicitor_slice_has_state_and_top_three_questions() -> None:
    theory = SessionTheory(what_user_came_in_for="x", confidence=0.7)
    s = context_slice_for(Consumer.ELICITOR, _view(), theory)
    assert s.facts is None and s.hypotheses is None
    assert s.open_questions is not None and len(s.open_questions) == 3
    assert s.user_state is not None and s.session_theory == theory


def test_navigator_and_checkpointer_see_everything() -> None:
    for consumer in (Consumer.NAVIGATOR, Consumer.CHECKPOINTER):
        s = context_slice_for(consumer, _view())
        assert s.hypotheses is not None and len(s.hypotheses) == 2
        assert s.open_questions is not None and len(s.open_questions) == 4
