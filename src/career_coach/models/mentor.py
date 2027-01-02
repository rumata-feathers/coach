"""Typed contracts for the mentor (docs/mentor.md)."""

from __future__ import annotations

from typing import Any, Literal, get_args

from pydantic import BaseModel, Field, ValidationInfo, field_validator, model_validator

from career_coach.models.agent_io import Citation, Finding
from career_coach.models.user_model import TurnSummary

ReplyKind = Literal["talk", "open", "deep", "plan"]
Missing = Literal["enjoys", "good_at", "avoids", "situation", "decision", "pick", "offer"]
MapKind = Literal["job", "own", "solo", "purpose", "odd"]

_MAX_PER_PART = 8
_MAX_ADDED = 30
_MAX_NOTE = 240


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

    added: list[str] = Field(
        default_factory=list, description="Notes from a CV or anything else they added."
    )

    @field_validator("*", mode="before")
    @classmethod
    def _as_short_list(cls, value: Any, info: ValidationInfo) -> Any:
        """Accept a lone string or null, and keep the newest notes."""
        if value is None:
            return []
        items = [value] if isinstance(value, str) else value
        most = _MAX_ADDED if info.field_name == "added" else _MAX_PER_PART
        return [i for i in items if i][-most:] if isinstance(items, list) else items

    def missing(self) -> list[str]:
        """What we still need before suggesting anything, in plain words.

        Hunches do not count: they are ours, not theirs. Nor does what they added: a
        CV says what someone did, not what they enjoy.
        """
        needed = {
            "what they enjoy": self.absorbs,
            "what they are good at": self.good_at,
            "what they want to avoid": self.drains,
            "their situation": self.situation,
        }
        return [name for name, notes in needed.items() if not notes]


class Question(BaseModel):
    """A question and why it is worth asking: each answer must lead somewhere else."""

    asks: str
    missing: Missing
    if_one: str
    if_other: str

    def leads_somewhere(self) -> bool:
        """False when no answer would change what the mentor does next."""
        one, other = self.if_one.strip().lower(), self.if_other.strip().lower()
        return bool(one and other) and one != other


class Direction(BaseModel):
    """One direction laid out in an "open" reply."""

    name: str
    kind: Literal["usual", "own", "rare"] = "usual"


class MentorInput(BaseModel):
    """Everything the mentor reads for one turn."""

    user_message: str = Field(..., min_length=1)
    portrait: Portrait = Field(default_factory=Portrait)
    recent_turns: list[TurnSummary] = Field(default_factory=list)
    findings: list[Finding] | None = Field(
        default=None, description="Search results; None means nothing was looked up yet."
    )
    feedback: str | None = Field(default=None, description="Why the last draft was refused.")
    just_added: list[str] = Field(
        default_factory=list, description="Notes from a file they added with this message."
    )


class MentorDraft(BaseModel):
    """What the model writes: a reply, or the searches it needs first."""

    portrait: Portrait = Field(default_factory=Portrait)
    kind: ReplyKind = "talk"
    insisted: bool = Field(
        default=False, description="They asked again for ideas after we held off."
    )
    asked_with: str = Field(
        default="", description="Their own words asking for ideas, or saying yes to an offer."
    )
    forget_added: bool = Field(
        default=False, description="They asked us to stop using what they added."
    )
    search: list[str] = Field(default_factory=list)
    question: Question | None = None
    directions: list[Direction] = Field(default_factory=list)
    reply: str = ""

    @field_validator("kind", mode="before")
    @classmethod
    def _known_kind(cls, value: object) -> object:
        """A made-up label must not cost the person the reply."""
        return value if value in ("talk", "open", "deep", "plan") else "talk"

    @field_validator("question", mode="before")
    @classmethod
    def _incomplete_is_none(cls, value: Any) -> Any:
        """A half-filled question counts as one without a reason, not a crash."""
        full = isinstance(value, dict) and value.keys() >= Question.model_fields.keys()
        known = full and value["missing"] in get_args(Missing)
        return value if known or isinstance(value, Question) else None

    @field_validator("reply", "asked_with", mode="before")
    @classmethod
    def _null_is_empty(cls, value: Any) -> Any:
        return "" if value is None else value


class MentorOutput(BaseModel):
    """A finished reply, or the searches to run before there can be one."""

    response_text: str
    kind: ReplyKind
    portrait: Portrait = Field(default_factory=Portrait)
    question: Question | None = None
    search: list[str] = Field(default_factory=list)
    removed: list[str] = Field(default_factory=list, description="Unsupported sentences cut.")
    citations: list[Citation] = Field(default_factory=list)
    failures: list[str] = Field(default_factory=list)
    tokens_in: int = 0
    tokens_out: int = 0
    fallback_reason: str | None = None


AddedKind = Literal["cv", "linkedin", "portfolio", "grades", "other", "unusable"]


class AddedNotes(BaseModel):
    """What we keep from a document the person added. The document itself is dropped."""

    kind: AddedKind = "other"
    notes: list[str] = Field(default_factory=list)
    labels: list[str] = Field(
        default_factory=list, description="Their situation in a few words each, for the map."
    )

    @field_validator("kind", mode="before")
    @classmethod
    def _known_kind(cls, value: object) -> object:
        return value if value in get_args(AddedKind) else "other"

    @model_validator(mode="before")
    @classmethod
    def _split(cls, data: Any) -> Any:
        """The reader sends each note with its label, so that no note is left off the map."""
        if not isinstance(data, dict) or not isinstance(data.get("notes"), list):
            return data
        pairs = [n for n in data["notes"] if isinstance(n, dict)]
        if not pairs:
            return data
        notes = [str(n.get("note") or "") if isinstance(n, dict) else n for n in data["notes"]]
        labels = [str(n.get("label") or "") for n in pairs]
        return {**data, "notes": notes, "labels": labels}

    @field_validator("notes", "labels", mode="after")
    @classmethod
    def _short(cls, value: list[str]) -> list[str]:
        return [n.strip()[:_MAX_NOTE] for n in value if n.strip()][:15]


class ReaderInput(BaseModel):
    """A reply about to be sent, and the chat it belongs to."""

    user_message: str
    reply: str
    added: list[str] = Field(default_factory=list)
    recent_turns: list[TurnSummary] = Field(default_factory=list)


AsksAbout = Literal["none", "pick", "decision", "other_person", "told", "story_detail", "them"]


class ReaderVerdict(BaseModel):
    """What a reply asks about, and whether it stays with something painful."""

    question: str = ""
    asks_about: AsksAbout = "none"
    exposed: str = ""
    weight: Literal["light", "heavy"] = "light"
    stays: bool = True

    @property
    def idle_question(self) -> bool:
        """The question cannot change how the mentor sees or advises them."""
        return self.asks_about in ("other_person", "told", "story_detail")

    @property
    def too_soon(self) -> bool:
        """They opened up and the reply moved on."""
        return self.weight == "heavy" and not self.stays
