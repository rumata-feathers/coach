"""Typed contracts for the mentor (docs/mentor.md)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from career_coach.models.agent_io import Citation, Finding
from career_coach.models.user_model import TurnSummary

ReplyKind = Literal["talk", "open", "deep"]
MapKind = Literal["job", "own", "solo", "purpose", "odd"]

_MAX_PER_PART = 8


class MapRoute(BaseModel):
    """One way of earning a living on the career map."""

    name: str
    line: str
    kind: MapKind
    start: str = ""
    needs: str = ""


class Portrait(BaseModel):
    """What the mentor has understood about the person, in their own words."""

    situation: list[str] = Field(default_factory=list, description="Age, place, school, work.")
    absorbs: list[str] = Field(default_factory=list, description="What they lose track of time in.")
    good_at: list[str] = Field(default_factory=list, description="What they or others say.")
    drains: list[str] = Field(default_factory=list, description="What they avoid or hate.")
    matters: list[str] = Field(default_factory=list, description="What they want from life.")
    limits: list[str] = Field(default_factory=list, description="Money, family, time, place.")
    hunches: list[str] = Field(default_factory=list, description="Our guesses, not yet confirmed.")

    @field_validator("*", mode="before")
    @classmethod
    def _as_short_list(cls, value: Any) -> Any:
        """Accept a lone string or null, and keep the newest notes."""
        if value is None:
            return []
        items = [value] if isinstance(value, str) else value
        return [i for i in items if i][-_MAX_PER_PART:] if isinstance(items, list) else items

    def knows_enough(self) -> bool:
        """True once there is a real basis for suggesting anything.

        We need what pulls them in, where they are in life, and two more sides
        of them. Hunches do not count: they are ours, not theirs.
        """
        others = (self.good_at, self.drains, self.matters, self.limits)
        return bool(self.situation and self.absorbs) and sum(map(bool, others)) >= 2


class MentorInput(BaseModel):
    """Everything the mentor reads for one turn."""

    user_message: str = Field(..., min_length=1)
    portrait: Portrait = Field(default_factory=Portrait)
    recent_turns: list[TurnSummary] = Field(default_factory=list)
    findings: list[Finding] | None = Field(
        default=None, description="Search results; None means nothing was looked up yet."
    )
    feedback: str | None = Field(default=None, description="Why the last draft was refused.")


class MentorDraft(BaseModel):
    """What the model writes: a reply, or the searches it needs first."""

    portrait: Portrait = Field(default_factory=Portrait)
    kind: ReplyKind = "talk"
    insisted: bool = Field(
        default=False, description="They asked again for ideas after we held off."
    )
    search: list[str] = Field(default_factory=list)
    reply: str = ""

    @field_validator("kind", mode="before")
    @classmethod
    def _known_kind(cls, value: object) -> object:
        """A made-up label must not cost the person the reply."""
        return value if value in ("talk", "open", "deep") else "talk"

    @field_validator("reply", mode="before")
    @classmethod
    def _null_is_empty(cls, value: Any) -> Any:
        return "" if value is None else value


class MentorOutput(BaseModel):
    """A finished reply, or the searches to run before there can be one."""

    response_text: str
    kind: ReplyKind
    portrait: Portrait = Field(default_factory=Portrait)
    search: list[str] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    fallback_reason: str | None = None
