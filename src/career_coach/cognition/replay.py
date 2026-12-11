"""Replay logged v1 turns through v2 cognition (the Milestone A gate).

The replayer re-runs the Session Theorist, the User Modeler and the
Navigator over a transcript, turn by turn, carrying the user view and
session theory forward in memory. It reuses each turn's logged
IntentPacket rather than calling the Understander again, and writes nothing:
the caller decides what to do with the :class:`ReplayRow` list.

``scripts/replay_cognition.py`` feeds it transcripts from the database.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, ValidationError

from career_coach.agents.session_theorist import SessionTheorist
from career_coach.agents.user_modeler import UserModeler
from career_coach.cognition.context_slicing import Consumer, context_slice_for
from career_coach.cognition.navigator import Navigator, NavigatorInput, fallback_directive
from career_coach.llm.factory import LLMFactory
from career_coach.models.cognition import (
    DIMENSION_PRIORITY,
    CompletenessVector,
    OpenQuestion,
    SessionTheory,
    UserView,
)
from career_coach.models.cognition_io import SessionTheoristInput, UserModelerInput
from career_coach.models.directive import Mode
from career_coach.models.intent import IntentPacket
from career_coach.models.user_model import TurnSummary

logger = logging.getLogger("career_coach.cognition.replay")

_RECENT = 5
_STATE_ABBREV = {"not_probed": "-", "partial": "p", "sufficient": "S", "contradictory": "!"}


class LoggedTurn(BaseModel):
    """One persisted v1 turn."""

    turn_id: UUID = Field(default_factory=uuid4)
    turn_index: int
    user_message: str
    assistant_message: str | None = None
    intent_packet: dict[str, Any] | None = None
    flow_used: str | None = None
    created_at: datetime | None = None


class LoggedFact(BaseModel):
    """One structured fact with the time it was first recorded."""

    key: str
    value: Any
    created_at: datetime | None = None


class ReplayRow(BaseModel):
    """What cognition decided for one logged turn."""

    turn_index: int
    user_message: str
    v1_flow: str | None
    move: str
    rule: str
    rationale: str
    dimension: str | None = None
    carried: list[str] = Field(default_factory=list)
    fallback_reason: str | None = None
    completeness: str = ""
    theory_confidence: float = 0.0
    confusion_signals: list[str] = Field(default_factory=list)
    coach_miss_signals: list[str] = Field(default_factory=list)
    unmet_request: str | None = None
    new_contradictions: list[str] = Field(default_factory=list)


def completeness_code(vector: CompletenessVector) -> str:
    """Compact one-character-per-dimension summary, in priority order."""
    return "".join(_STATE_ABBREV[vector.get(d).state] for d in DIMENSION_PRIORITY)


class CognitionReplayer:
    """Runs cognition over a transcript without touching the database."""

    def __init__(self, factory: LLMFactory) -> None:
        """Build the cognition agents on ``factory``."""
        self._theorist = SessionTheorist(factory)
        self._modeler = UserModeler(factory)
        self._navigator = Navigator()

    async def replay(
        self,
        turns: list[LoggedTurn],
        facts: list[LoggedFact] | None = None,
        *,
        mode: Mode = "coach",
    ) -> list[ReplayRow]:
        """Replay ``turns`` (one session, in order) and return one row each.

        Facts are revealed to cognition only once their ``created_at`` is at
        or before the turn's, approximating what v1 knew at the time.
        """
        view = UserView()
        theory: SessionTheory | None = None
        recent: list[TurnSummary] = []
        since_checkpoint = 0
        rows: list[ReplayRow] = []

        for turn in sorted(turns, key=lambda t: t.turn_index):
            intent = _intent_of(turn)
            if intent is None:
                logger.warning("Turn %s has no usable intent packet; skipped.", turn.turn_index)
                continue
            view = view.model_copy(update={"facts": _facts_at(facts or [], turn.created_at)})

            theory_res = await self._theorist.run(
                SessionTheoristInput(
                    user_message=turn.user_message,
                    intent=intent,
                    recent_turns=recent,
                    prior_theory=theory,
                    context=context_slice_for(Consumer.SESSION_THEORIST, view),
                    turn_index=turn.turn_index,
                )
            )
            model_res, new_view, new_contras = await self._modeler.run(
                UserModelerInput(
                    user_message=turn.user_message,
                    intent=intent,
                    recent_turns=recent,
                    prior_view=view,
                    turn_index=turn.turn_index,
                )
            )
            cards = [
                OpenQuestion(
                    question=c.suggested_question or c.summary, priority=1, source="reactive"
                )
                for c in new_contras
            ]
            view = new_view.model_copy(
                update={"open_questions_queue": cards + new_view.open_questions_queue}
            )
            theory = theory_res.value

            if model_res.fallback_reason is not None:
                directive = fallback_directive(
                    reason=f"user_modeler: {model_res.fallback_reason}",
                    specific_ask=intent.specific_ask,
                    view=view,
                    mode=mode,
                    turn_index=turn.turn_index,
                )
            else:
                directive = self._navigator.decide(
                    NavigatorInput(
                        intent=intent,
                        session_theory=theory,
                        theory_is_fallback=theory_res.fallback_reason is not None,
                        user_view=view,
                        turn_index=turn.turn_index,
                        turns_since_checkpoint=since_checkpoint,
                        session_mode=mode,
                    )
                )

            if directive.rule == "reactive_card":
                asked = directive.scope.primary_question
                view = view.model_copy(
                    update={
                        "open_questions_queue": [
                            q
                            for q in view.open_questions_queue
                            if not (q.source == "reactive" and q.question == asked)
                        ]
                    }
                )
            since_checkpoint = 0 if directive.move == "checkpoint" else since_checkpoint + 1

            rows.append(
                ReplayRow(
                    turn_index=turn.turn_index,
                    user_message=turn.user_message,
                    v1_flow=turn.flow_used,
                    move=directive.move,
                    rule=directive.rule,
                    rationale=directive.rationale,
                    dimension=directive.scope.dimension_to_probe,
                    carried=directive.open_questions_to_carry,
                    fallback_reason=directive.fallback_reason,
                    completeness=completeness_code(view.completeness),
                    theory_confidence=theory.confidence,
                    confusion_signals=theory.confusion_signals,
                    coach_miss_signals=theory.coach_miss_signals,
                    unmet_request=theory.unmet_request,
                    new_contradictions=[c.summary for c in new_contras],
                )
            )
            recent = [
                *recent,
                TurnSummary(
                    turn_id=turn.turn_id,
                    turn_index=turn.turn_index,
                    user_message=turn.user_message,
                    assistant_message=turn.assistant_message,
                    intent=intent.turn_intent,
                ),
            ][-_RECENT:]
        return rows


def _intent_of(turn: LoggedTurn) -> IntentPacket | None:
    if not turn.intent_packet:
        return None
    try:
        return IntentPacket.model_validate(turn.intent_packet)
    except (ValidationError, ValueError):
        return None


def _facts_at(facts: list[LoggedFact], at: datetime | None) -> dict[str, Any]:
    return {
        f.key: f.value for f in facts if at is None or f.created_at is None or f.created_at <= at
    }
