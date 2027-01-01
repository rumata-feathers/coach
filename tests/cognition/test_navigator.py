"""Navigator rule table (Milestone A, docs/v2_review.md §3)."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

import pytest

from career_coach.cognition.navigator import Navigator, NavigatorInput, fallback_directive
from career_coach.models.cognition import (
    CORE_DIMENSIONS,
    CompletenessVector,
    OpenQuestion,
    SessionTheory,
    UserView,
)
from career_coach.models.intent import IntentPacket


def _intent(**overrides: Any) -> IntentPacket:
    base: dict[str, Any] = {
        "session_theory": "",
        "turn_intent": "explore",
        "specific_ask": "What could I do after a biology degree?",
        "emotional_tenor": "curious",
        "clarity_score": 0.8,
    }
    base.update(overrides)
    return IntentPacket.model_validate(base)


def _view(
    covered: tuple[str, ...] = CORE_DIMENSIONS,
    *,
    facts: int = 6,
    questions: list[OpenQuestion] | None = None,
) -> UserView:
    completeness = CompletenessVector.model_validate({d: {"state": "partial"} for d in covered})
    return UserView(
        facts={f"k{i}": i for i in range(facts)},
        completeness=completeness,
        open_questions_queue=questions or [],
    )


def _theory(**overrides: Any) -> SessionTheory:
    base: dict[str, Any] = {"confidence": 0.8}
    base.update(overrides)
    return SessionTheory.model_validate(base)


def _decide(**kw: Any) -> str:
    nav_kw: dict[str, Any] = {
        "intent": _intent(),
        "session_theory": _theory(),
        "user_view": _view(),
        "turn_index": 4,
        "turns_since_checkpoint": 4,
    }
    nav_kw.update(kw)
    d = Navigator().decide(NavigatorInput(**nav_kw))
    return f"{d.move}/{d.rule}"


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        # Rule 1: checkpoint.
        (
            {"session_theory": _theory(confidence=0.2), "turns_since_checkpoint": 5},
            "checkpoint/checkpoint_confusion",
        ),
        (
            {"session_theory": _theory(confidence=0.2), "turns_since_checkpoint": 4},
            "answer_grounded/default_answer",
        ),
        (
            {
                "session_theory": _theory(confidence=0.2),
                "turns_since_checkpoint": 6,
                "turn_index": 2,
            },
            "answer_grounded/default_answer",
        ),
        (
            {
                "session_theory": _theory(confidence=0.2),
                "theory_is_fallback": True,
                "turns_since_checkpoint": 6,
            },
            "answer_grounded/default_answer",
        ),
        ({"turns_since_checkpoint": 10}, "checkpoint/checkpoint_interval"),
        # Rule 2: waved off beats elicitation.
        (
            {"session_theory": _theory(user_waved_off_questions=True), "user_view": _view(())},
            "calibrated_partial/waved_off",
        ),
        # Rule 2b: an unmet explicit request beats cards, elicitation and the interval.
        (
            {"session_theory": _theory(unmet_request="DCM salary chart"), "user_view": _view(())},
            "answer_grounded/explicit_request",
        ),
        (
            {
                "intent": _intent(turn_intent="research"),
                "session_theory": _theory(unmet_request="DCM salary chart with sources"),
                "user_view": _view(()),
            },
            "deliberate/explicit_research",
        ),
        (
            {
                "intent": _intent(turn_intent="decide"),
                "session_theory": _theory(unmet_request="Pick between the two offers"),
            },
            "answer_grounded/explicit_request",
        ),
        (
            {"session_theory": _theory(unmet_request="x"), "turns_since_checkpoint": 12},
            "answer_grounded/explicit_request",
        ),
        (
            {
                "session_theory": _theory(confidence=0.2, unmet_request="x"),
                "turns_since_checkpoint": 6,
            },
            "answer_grounded/explicit_request",
        ),
        # Coach misses are not confusion.
        (
            {
                "session_theory": _theory(coach_miss_signals=["asked for chart", "again"]),
                "turns_since_checkpoint": 6,
            },
            "answer_grounded/default_answer",
        ),
        # Rule 3: reactive card.
        (
            {
                "user_view": _view(
                    (),
                    questions=[
                        OpenQuestion(
                            question="Earlier you said X?",
                            source="reactive",
                            priority=1,
                            card_id=uuid4(),
                        )
                    ],
                )
            },
            "elicit/reactive_card",
        ),
        # Rule 4: unprobed core, mode-dependent threshold.
        ({"user_view": _view(CORE_DIMENSIONS[:2])}, "elicit/core_unprobed"),
        ({"user_view": _view(CORE_DIMENSIONS[:3])}, "answer_grounded/default_answer"),
        (
            {"user_view": _view(CORE_DIMENSIONS[:2]), "session_mode": "researcher"},
            "answer_grounded/default_answer",
        ),
        # Rules 5 and 6: decisions.
        (
            {
                "intent": _intent(turn_intent="decide"),
                "session_theory": _theory(user_demonstrated_landscape_awareness=True),
            },
            "deliberate/deliberate_ready",
        ),
        ({"intent": _intent(turn_intent="decide")}, "calibrated_partial/decide_not_ready"),
        (
            {"intent": _intent(turn_intent="decide"), "session_mode": "researcher"},
            "deliberate/deliberate_ready",
        ),
        (
            {
                "intent": _intent(turn_intent="decide"),
                "session_theory": _theory(user_demonstrated_landscape_awareness=True),
                "user_view": _view(facts=2),
            },
            "calibrated_partial/decide_not_ready",
        ),
        # Rule 7: default.
        ({"intent": _intent(budget_hint="quick")}, "answer_grounded/quick_answer"),
    ],
)
def test_rule_table(kwargs: dict[str, Any], expected: str) -> None:
    assert _decide(**kwargs) == expected


def test_first_turn_elicits_todays_driver() -> None:
    d = Navigator().decide(
        NavigatorInput(intent=_intent(), session_theory=SessionTheory(), user_view=UserView())
    )
    assert d.move == "elicit"
    assert d.scope.dimension_to_probe == "todays_driver"
    assert d.voice_constraints.ban_advice_verbs
    assert d.voice_constraints.must_carry_questions == 1


def test_reactive_card_carries_card_id_and_question() -> None:
    card_id = uuid4()
    view = _view(questions=[OpenQuestion(question="Q?", source="reactive", card_id=card_id)])
    d = Navigator().decide(
        NavigatorInput(intent=_intent(), session_theory=_theory(), user_view=view, turn_index=3)
    )
    assert d.scope.card_id == card_id
    assert d.open_questions_to_carry == ["Q?"]


def test_default_answer_carries_one_question_in_coach_mode_only() -> None:
    view = _view(questions=[OpenQuestion(question="What drains you?", priority=2)])
    coach = Navigator().decide(
        NavigatorInput(intent=_intent(), session_theory=_theory(), user_view=view)
    )
    research = Navigator().decide(
        NavigatorInput(
            intent=_intent(), session_theory=_theory(), user_view=view, session_mode="researcher"
        )
    )
    assert coach.open_questions_to_carry == ["What drains you?"]
    assert coach.voice_constraints.must_carry_questions == 1
    assert research.open_questions_to_carry == []
    assert research.voice_constraints.target_length == "long"


def test_vent_bans_advice() -> None:
    d = Navigator().decide(
        NavigatorInput(
            intent=_intent(turn_intent="vent"), session_theory=_theory(), user_view=_view()
        )
    )
    assert d.move == "answer_grounded"
    assert d.voice_constraints.ban_advice_verbs


def test_waved_off_names_gaps_without_questions() -> None:
    d = Navigator().decide(
        NavigatorInput(
            intent=_intent(),
            session_theory=_theory(user_waved_off_questions=True),
            user_view=_view(()),
        )
    )
    assert d.voice_constraints.name_gaps
    assert d.voice_constraints.must_carry_questions == 0
    assert d.open_questions_to_carry == []


def test_fallback_directive_is_elicit() -> None:
    d = fallback_directive(reason="user_modeler: parse", specific_ask="x", view=_view(()))
    assert d.move == "elicit"
    assert d.rule == "fallback"
    assert d.fallback_reason == "user_modeler: parse"
    assert d.scope.dimension_to_probe == "todays_driver"


def test_unmet_request_blank_strings_are_none() -> None:
    for blank in ("", "null", " None "):
        assert SessionTheory(unmet_request=blank).unmet_request is None


def test_explicit_request_scopes_to_the_request() -> None:
    d = Navigator().decide(
        NavigatorInput(
            intent=_intent(),
            session_theory=_theory(unmet_request="Compare DCM and S&T pay"),
            user_view=_view(),
        )
    )
    assert d.scope.primary_question == "Compare DCM and S&T pay"
    assert d.open_questions_to_carry == []


@pytest.mark.parametrize("questions", [0, 1])
def test_keeps_asking_until_the_cap(questions: int) -> None:
    d = Navigator().decide(
        NavigatorInput(
            intent=_intent(),
            session_theory=_theory(),
            user_view=_view(()),
            question_turns=questions,
        )
    )
    assert d.move == "elicit"


def test_two_questions_are_enough_then_show_the_map() -> None:
    d = Navigator().decide(
        NavigatorInput(
            intent=_intent(turn_intent="explore"),
            session_theory=_theory(),
            user_view=_view(()),
            question_turns=2,
        )
    )
    assert (d.move, d.scope.topic_level, d.rule) == ("landscape_map", "market", "asked_enough")


def test_two_questions_are_enough_then_answer_a_decision() -> None:
    d = Navigator().decide(
        NavigatorInput(
            intent=_intent(turn_intent="decide"),
            session_theory=_theory(),
            user_view=_view((), questions=[OpenQuestion(question="Q?", source="reactive")]),
            question_turns=2,
        )
    )
    assert d.move == "calibrated_partial"
    assert d.open_questions_to_carry == []
    assert d.voice_constraints.must_carry_questions == 0
