"""Typed contracts for the career atlas.

The map is the shared memory. Agents never rewrite it: they send :class:`MapEdits`,
and :meth:`CareerMap.apply` adds and corrects. Nothing is ever removed, and words put
in the person's mouth are dropped when they never said them.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

Fit = Literal["strong", "possible", "unsure", "poor"]
BranchKind = Literal["area", "job", "own"]
Standing = Literal["said", "hunch", "wrong"]
Role = Literal["listener", "mapper", "voice"]


def slug(name: str) -> str:
    """The key a name is stored under, so small differences in spelling still match."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


class Reason(BaseModel):
    """Something that drives the person: the why behind the things they mention."""

    name: str = Field(..., min_length=1, description="Two to four plain words.")
    reading: str = Field(default="", description="What we make of it, written to them.")
    standing: Standing = "hunch"
    pulls: bool = Field(default=True, description="False when it pushes them away.")
    weight: str = Field(default="", description="How much it matters to them, and how we know.")
    quotes: list[str] = Field(default_factory=list)


class Branch(BaseModel):
    """A kind of work, a job, or something of their own to start."""

    name: str = Field(..., min_length=1)
    kind: BranchKind = "job"
    parent: str = Field(default="", description="Name of the area it belongs to.")
    because: list[str] = Field(default_factory=list, description="Names of reasons it serves.")
    fit: Fit = "unsure"
    why: str = Field(default="", description="One line on why it is, or is not, for them.")
    doubt: str = Field(default="", description="The best argument against it for them.")
    liked_with: str = Field(default="", description="Their words when they said they like it.")
    refused_with: str = Field(default="", description="Their words when they turned it down.")

    @field_validator("fit", mode="before")
    @classmethod
    def _known_fit(cls, value: Any) -> Any:
        return value if value in ("strong", "possible", "unsure", "poor") else "unsure"

    @field_validator("kind", mode="before")
    @classmethod
    def _known_kind(cls, value: Any) -> Any:
        return value if value in ("area", "job", "own") else "job"

    @field_validator("parent", "why", "doubt", "liked_with", "refused_with", mode="before")
    @classmethod
    def _null_is_empty(cls, value: Any) -> Any:
        return "" if value is None else value


class MapEdits(BaseModel):
    """What an agent wants to add to the map or correct on it."""

    facts: list[str] = Field(default_factory=list, description="Their situation, newly learned.")
    reasons: list[Reason] = Field(default_factory=list)
    branches: list[Branch] = Field(default_factory=list)


class CareerMap(BaseModel):
    """Everything understood and opened so far."""

    facts: list[str] = Field(default_factory=list)
    reasons: dict[str, Reason] = Field(default_factory=dict)
    branches: dict[str, Branch] = Field(default_factory=dict)

    def apply(self, edits: MapEdits, said: str) -> CareerMap:
        """A new map with ``edits`` merged in. ``said`` is everything the person wrote."""
        heard = _letters(said)

        def real(quote: str) -> bool:
            return bool(_letters(quote)) and _letters(quote) in heard

        facts = [*self.facts, *(f for f in edits.facts if f and f not in self.facts)]
        reasons = dict(self.reasons)
        for new in edits.reasons:
            old = reasons.get(slug(new.name))
            quotes = [q for q in new.quotes if real(q)]
            if old:
                quotes = [*old.quotes, *(q for q in quotes if q not in old.quotes)]
            standing: Standing = "hunch" if new.standing == "said" and not quotes else new.standing
            reasons[slug(new.name)] = new.model_copy(
                update={"quotes": quotes, "standing": standing}
            )
        branches = dict(self.branches)
        for branch in edits.branches:
            branches[slug(branch.name)] = _merge(branches.get(slug(branch.name)), branch, real)
        return CareerMap(facts=facts, reasons=reasons, branches=branches)

    def new_since(self, before: CareerMap) -> list[str]:
        """Names of branches that ``before`` did not have."""
        return [b.name for key, b in self.branches.items() if key not in before.branches]


def _merge(old: Branch | None, new: Branch, real: Any) -> Branch:
    """Keep what they told us about a branch; only their own words can turn it down."""
    liked = new.liked_with if real(new.liked_with) else ""
    refused = new.refused_with if real(new.refused_with) else ""
    if old:
        refused = refused or ("" if liked and liked != old.liked_with else old.refused_with)
        liked = liked or old.liked_with
    fit = new.fit
    if refused:
        fit = "poor"
    elif liked and fit == "poor":
        fit = old.fit if old and old.fit != "poor" else "possible"
    update: dict[str, Any] = {"liked_with": liked, "refused_with": refused, "fit": fit}
    if old:
        update |= {
            "parent": new.parent or old.parent,
            "because": new.because or old.because,
            "why": new.why or old.why,
            "doubt": new.doubt or old.doubt,
        }
    return new.model_copy(update=update)


class Exchange(BaseModel):
    """One message of theirs and our reply."""

    student: str
    mentor: str


class TurnView(BaseModel):
    """What every agent can see: the shared map and the conversation."""

    message: str = Field(..., min_length=1)
    history: list[Exchange] = Field(default_factory=list)
    map: CareerMap = Field(default_factory=CareerMap)
    added: list[str] = Field(default_factory=list, description="Notes from a CV.")

    def said(self) -> str:
        """Everything the person wrote, for checking quotes."""
        return "\n".join([*(e.student for e in self.history), self.message])


class Task(BaseModel):
    """A view plus what one agent is asked to work on."""

    view: TurnView
    notes: str = Field(default="", description="From a colleague, for this turn.")
    objections: list[str] = Field(default_factory=list, description="From the advocate.")
    draft: str = Field(default="", description="The reply under review or being rewritten.")
    lens: str = Field(default="", description="Where a scout should look.")
    proposals: list[Branch] = Field(default_factory=list, description="For the sifter.")
    fresh: list[str] = Field(default_factory=list, description="Branches added this turn.")


class Heard(BaseModel):
    """The listener's reading of the newest message."""

    edits: MapEdits = Field(default_factory=MapEdits)
    notes: str = Field(default="", description="What matters now, and what was only passing.")


class Proposed(BaseModel):
    """Branches worth putting on the map."""

    edits: MapEdits = Field(default_factory=MapEdits)
    notes: str = ""


class Written(BaseModel):
    """A reply, with map edits when the same agent also reads and maps."""

    edits: MapEdits = Field(default_factory=MapEdits)
    reply: str = Field(..., min_length=1)


class Objection(BaseModel):
    """One thing the advocate will not let pass."""

    to: Role
    problem: str
    instead: str = ""


class Review(BaseModel):
    """What the advocate sends back. Empty when the work holds up."""

    objections: list[Objection] = Field(default_factory=list)


class Sifted(BaseModel):
    """What survives of the scouts' proposals, and why the rest did not."""

    edits: MapEdits = Field(default_factory=MapEdits)
    cut: list[str] = Field(default_factory=list)


class AgentCall(BaseModel):
    """One model call, for cost and speed."""

    agent: str
    tokens_in: int
    tokens_out: int
    seconds: float
    failed: bool = False


class TurnResult(BaseModel):
    """A finished turn of any system."""

    reply: str
    map: CareerMap
    calls: list[AgentCall] = Field(default_factory=list)
    reply_seconds: float = Field(default=0.0, description="Until the person can read the reply.")
    total_seconds: float = Field(default=0.0, description="Until the map is settled too.")
    notes: list[str] = Field(default_factory=list, description="Objections and cuts.")
