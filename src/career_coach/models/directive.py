"""The Directive — the contract between Cognition and Production (SPEC_v2 §3).

Cognition decides *what* a turn does and emits exactly one Directive.
Production executes it and never re-decides the move (principle 9).
"""

from __future__ import annotations

from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field

from career_coach.models.cognition import (
    CompletenessVector,
    Contradiction,
    Correction,
    Dimension,
    OpenQuestion,
    SessionTheory,
    UserState,
)
from career_coach.models.intent import TopicLevel
from career_coach.models.user_model import Hypothesis

Move = Literal[
    "elicit",
    "landscape_map",
    "answer_grounded",
    "deliberate",
    "calibrated_partial",
    "checkpoint",
]
Mode = Literal["coach", "researcher"]


class VoiceConstraints(BaseModel):
    """How the producer must sound for this turn."""

    target_length: Literal["short", "medium", "long"] = "medium"
    breadth_first: bool = True
    name_gaps: bool = False
    ban_advice_verbs: bool = False
    must_carry_questions: int = Field(default=0, ge=0, le=2)


class DirectiveScope(BaseModel):
    """What the turn is about."""

    primary_question: str
    dimension_to_probe: Dimension | None = None
    hypothesis_to_test: UUID | None = None
    landscape_required: bool = False
    topic_level: TopicLevel = "none"
    topic_path: list[str] = Field(default_factory=list)
    needs_facts: bool = Field(
        default=False, description="Look things up even for an overview, because they asked."
    )
    card_id: UUID | None = Field(
        default=None, description="Re-examination card this turn asks (consumed on persist)."
    )


class ContextSlice(BaseModel):
    """The part of the user model one consumer is allowed to see (SPEC_v2 §8).

    ``None`` means "not included for this consumer"; an empty container means
    "included, nothing known".
    """

    facts: dict[str, Any] | None = None
    hypotheses: list[Hypothesis] | None = None
    completeness: CompletenessVector | None = None
    user_state: UserState | None = None
    open_questions: list[OpenQuestion] | None = None
    recent_corrections: list[Correction] | None = None
    contradictions: list[Contradiction] | None = None
    session_theory: SessionTheory | None = None


class Directive(BaseModel):
    """One turn's plan, produced by the Navigator."""

    mode: Mode = "coach"
    move: Move
    scope: DirectiveScope
    voice_constraints: VoiceConstraints = Field(default_factory=VoiceConstraints)
    open_questions_to_carry: list[str] = Field(default_factory=list)
    rationale: str
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    rule: str = Field(..., description="Identifier of the Navigator rule that fired.")
    fallback_reason: str | None = None
    directive_id: UUID | None = None
