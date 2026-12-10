"""Typed inputs for v2 cognition and production agents."""

from __future__ import annotations

from pydantic import BaseModel, Field

from career_coach.models.cognition import SessionTheory, UserView
from career_coach.models.directive import ContextSlice, Directive
from career_coach.models.intent import IntentPacket
from career_coach.models.user_model import TurnSummary


class SessionTheoristInput(BaseModel):
    """Everything the Session Theorist reads for one turn."""

    user_message: str = Field(..., min_length=1)
    intent: IntentPacket
    recent_turns: list[TurnSummary] = Field(default_factory=list)
    prior_theory: SessionTheory | None = None
    context: ContextSlice = Field(default_factory=ContextSlice)
    turn_index: int = Field(default=0, ge=0)


class UserModelerInput(BaseModel):
    """Everything the per-turn User Modeler reads."""

    user_message: str = Field(..., min_length=1)
    intent: IntentPacket
    recent_turns: list[TurnSummary] = Field(default_factory=list)
    prior_view: UserView = Field(default_factory=UserView)
    turn_index: int = Field(default=0, ge=0)


class ProducerInput(BaseModel):
    """What every v2 producer receives: the Directive plus its context slice."""

    directive: Directive
    user_message: str = Field(..., min_length=1)
    context: ContextSlice
    recent_turns: list[TurnSummary] = Field(default_factory=list)
    turn_index: int = Field(default=0, ge=0)
    critic_feedback: str | None = None


class ProducerOutput(BaseModel):
    """What a v2 producer hands back to the pipeline."""

    response_text: str
    precheck_failures: list[str] = Field(
        default_factory=list, description="Pre-check failures left after the retry."
    )
    retry_count: int = Field(default=0, ge=0)
    fallback_reason: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
