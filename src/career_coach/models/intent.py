"""The :class:`IntentPacket` — Understander's output, Orchestrator's input.

Keeping it in its own module makes it easy to import without circular
dependencies; every other agent I/O schema references it.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

TurnIntent = Literal["explore", "decide", "reflect", "research", "vent"]
BudgetHint = Literal["quick", "standard", "deep"]
TopicLevel = Literal["none", "market", "field", "branch", "role", "apply"]
"""How far down the career tree the student is asking.

``market`` is the whole map, ``field`` is finance, ``branch`` is trading,
``role`` is quant trader, ``apply`` is getting one concrete job. ``none`` means
the message is about the student, not about what exists.
"""

_MAX_PATH = 5


class IntentPacket(BaseModel):
    """Structured distillation of a user message.

    See SPEC §6.1. Two invariants encoded here:

    * ``clarity_score`` is in ``[0, 1]``.
    * Asking a clarifying question is only allowed when the intent is not
      cheap — cheap turns should short-circuit to the Coach regardless.
    """

    session_theory: str = Field(
        ..., description="Updated working theory after considering this message."
    )
    turn_intent: TurnIntent
    specific_ask: str = Field(..., description="Distilled concrete ask in one sentence.")
    emotional_tenor: str = Field(
        ..., description="One short phrase describing affect (e.g. 'anxious', 'curious')."
    )
    clarity_score: float = Field(..., ge=0.0, le=1.0)
    needs_clarification: bool = False
    clarification_question: str | None = None
    inferred_constraints: list[str] = Field(default_factory=list)
    budget_hint: BudgetHint = "standard"
    topic_level: TopicLevel = "none"
    needs_facts: bool = Field(
        default=False, description="They asked for pay, dates, openings or requirements."
    )
    country: str | None = Field(
        default=None, description="Where the student is, stated or clear from cues."
    )
    life_stage: str | None = Field(
        default=None, description="Where they are in school, university or work right now."
    )
    topic_path: list[str] = Field(
        default_factory=list,
        description="Career-tree trail, widest first, e.g. ['Finance', 'Trading'].",
    )

    @field_validator("topic_path", mode="before")
    @classmethod
    def _clean_path(cls, value: object) -> list[str]:
        """Drop blanks and repeats; a malformed path must not fail the turn."""
        if not isinstance(value, list):
            return []
        path: list[str] = []
        for item in value:
            name = str(item).strip()[:60] if item is not None else ""
            if name and name.lower() not in {p.lower() for p in path}:
                path.append(name)
        return path[:_MAX_PATH]

    @model_validator(mode="after")
    def _level_needs_a_path(self) -> IntentPacket:
        """Below ``market``, a level without a path has nothing to open."""
        if self.topic_level == "market":
            self.topic_path = []
        elif self.topic_level != "none" and not self.topic_path:
            self.topic_level = "none"
        return self

    def _validate_clarification_rule(self) -> IntentPacket:
        """Enforce SPEC §6.1: don't block cheap turns with clarifying questions."""
        if self.needs_clarification and self.budget_hint == "quick":
            raise ValueError("needs_clarification must be False when budget_hint == 'quick'.")
        if self.needs_clarification and self.clarity_score >= 0.5:
            raise ValueError("needs_clarification must be False when clarity_score >= 0.5.")
        if self.needs_clarification and not self.clarification_question:
            raise ValueError("clarification_question is required when needs_clarification is True.")
        return self

    def model_post_init(self, __context: object) -> None:
        """Pydantic v2 hook — runs after default validation."""
        self._validate_clarification_rule()
