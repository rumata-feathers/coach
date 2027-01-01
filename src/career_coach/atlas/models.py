"""Typed contracts for the career atlas.

The map is the shared memory. Agents never rewrite it: they send :class:`MapEdits`,
and :meth:`CareerMap.apply` adds and corrects. Nothing is ever removed, and words put
in the person's mouth are dropped when they never said them.
"""

from __future__ import annotations

import re
from typing import Any, Literal, TypeVar

from pydantic import BaseModel, Field, field_validator, model_validator

from career_coach.models.agent_io import Finding

Fit = Literal["strong", "possible", "unsure", "poor"]
BranchKind = Literal["area", "job", "own"]
Standing = Literal["said", "hunch", "wrong"]
Role = Literal["listener", "mapper", "voice"]
ItemT = TypeVar("ItemT")


def slug(name: str) -> str:
    """The key a name is stored under, so small differences in spelling still match."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


# Buttons on the page that send a ready-made message. Curiosity is not liking, and the
# words are ours, so they are never quoted as the person's own.
_READY_MADE = re.compile(
    r"^(?:Show me more in .+\.|Tell me about .+\. Why me\?|What is a day like in .+\?"
    r"|What else is like .+\?|What other work is made of .+\?"
    r"|.+: what (?:is a day like|else is like it)\?)$"
)
_MARKER = re.compile(r"\s*\[\d+\]")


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
    merges: list[str] = Field(
        default_factory=list, description="Names of reasons that turned out to be this one."
    )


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
    merges: list[str] = Field(
        default_factory=list, description="Names of branches that are the same as this one."
    )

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

    @field_validator("why", "doubt")
    @classmethod
    def _no_source_numbers(cls, value: str) -> str:
        """Source numbers mean something under a reply, and nothing on the map."""
        return _MARKER.sub("", value)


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
        reasons, branches = dict(self.reasons), dict(self.branches)
        for new in edits.reasons:
            key = slug(new.name)
            olds = _take(reasons, [new.name, *new.merges])
            known = [q for old in olds for q in old.quotes]
            quotes = list(dict.fromkeys([*known, *(q for q in new.quotes if real(q))]))
            standing: Standing = "hunch" if new.standing == "said" and not quotes else new.standing
            reasons[key] = new.model_copy(
                update={"quotes": quotes, "standing": standing, "merges": []}
            )
            _rename(branches, {slug(n) for n in new.merges}, new.name, "because")
        for branch in edits.branches:
            olds_b = _take(branches, [branch.name, *branch.merges])
            merged = branch
            previous: list[Branch | None] = [*olds_b] or [None]
            for old in previous:
                merged = _merge(old, merged, real)
            branches[slug(branch.name)] = merged.model_copy(update={"merges": []})
            _rename(branches, {slug(n) for n in branch.merges}, branch.name, "parent")
        return CareerMap(facts=facts, reasons=reasons, branches=branches)

    def apply_all(self, edits: list[MapEdits], said: str) -> CareerMap:
        """Merge several agents' edits, in order."""
        drawn = self
        for one in edits:
            drawn = drawn.apply(one, said)
        return drawn

    def new_since(self, before: CareerMap) -> list[str]:
        """Names of branches that ``before`` did not have."""
        return [b.name for key, b in self.branches.items() if key not in before.branches]


def _take(items: dict[str, ItemT], names: list[str]) -> list[ItemT]:
    """Remove and return the items stored under ``names``."""
    return [items.pop(key) for key in dict.fromkeys(map(slug, names)) if key in items]


def _rename(branches: dict[str, Branch], old: set[str], new: str, field: str) -> None:
    """Point every branch that used an absorbed name at the one that took it over."""
    if not old:
        return
    for key, branch in branches.items():
        if field == "parent" and slug(branch.parent) in old and key != slug(new):
            branches[key] = branch.model_copy(update={"parent": new})
        if field == "because" and any(slug(n) in old for n in branch.because):
            names = [new if slug(n) in old else n for n in branch.because]
            branches[key] = branch.model_copy(update={"because": list(dict.fromkeys(names))})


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
    whisper: str = Field(default="", description="What the advocate told the mentor last time.")

    def said(self) -> str:
        """Everything the person wrote, for checking quotes."""
        words = [*(e.student for e in self.history), self.message]
        return "\n".join(w for w in words if not _READY_MADE.match(w.strip()))


class Clue(BaseModel):
    """One thing they named, and the kind of thing it stands for."""

    said: str = ""
    kind: str = ""
    others: list[str] = Field(default_factory=list)


class Overview(BaseModel):
    """What can be seen from above and not from inside the newest message."""

    clues: list[Clue] = Field(default_factory=list)
    corner: str = Field(default="", description="Where the talk has been stuck, if it has.")
    elsewhere: str = Field(default="", description="A reason of theirs nobody has followed yet.")

    @field_validator("corner", "elsewhere", mode="before")
    @classmethod
    def _null_is_empty(cls, value: Any) -> Any:
        return "" if value is None else value

    def worth_exploring(self) -> bool:
        """Whether the map should grow even if the mentor did not ask for it."""
        return bool(self.elsewhere.strip()) or any(c.kind and c.others for c in self.clues)


class Task(BaseModel):
    """A view plus what one agent is asked to work on."""

    view: TurnView
    notes: str = Field(default="", description="From a colleague, for this turn.")
    overview: Overview | None = Field(default=None, description="From the lookout.")
    objections: list[str] = Field(default_factory=list, description="From the advocate.")
    draft: str = Field(default="", description="The reply under review or being rewritten.")
    lens: str = Field(default="", description="Where a scout should look.")
    proposals: list[Branch] = Field(default_factory=list, description="For the sifter.")
    fresh: list[str] = Field(default_factory=list, description="Branches added this turn.")
    can_search: bool = Field(default=False, description="The talker may look facts up.")
    findings: list[Finding] | None = Field(
        default=None, description="What a search found; None means nothing was looked up yet."
    )


class Heard(BaseModel):
    """The listener's reading of the newest message."""

    edits: MapEdits = Field(default_factory=MapEdits)
    notes: str = Field(default="", description="What matters now, and what was only passing.")


class Proposed(BaseModel):
    """Branches worth putting on the map."""

    edits: MapEdits = Field(default_factory=MapEdits)
    notes: str = ""


class World(BaseModel):
    """Where a reason is at its strongest, thought up before any job title."""

    reason: str = ""
    where: list[str] = Field(default_factory=list)


class Charted(BaseModel):
    """The next branches, with the worlds they came from."""

    worlds: list[World] = Field(default_factory=list)
    edits: MapEdits = Field(default_factory=MapEdits)


class Written(BaseModel):
    """A reply, with map edits when the same agent also reads and maps."""

    edits: MapEdits = Field(default_factory=MapEdits)
    search: list[str] = Field(default_factory=list, description="Queries it needs first.")
    reply: str = ""
    explore: str = Field(default="", description="What scouts should look for now, if anything.")

    @model_validator(mode="after")
    def _says_something(self) -> Written:
        """An empty reply is a failed call, unless it is waiting for a search."""
        if not self.reply.strip() and not self.search:
            raise ValueError("reply is empty")
        return self


class Objection(BaseModel):
    """One thing the advocate will not let pass."""

    to: Role
    problem: str
    instead: str = ""


class Review(BaseModel):
    """What the advocate sends back. Empty when the work holds up."""

    objections: list[Objection] = Field(default_factory=list)
    whisper: str = Field(default="", description="For the mentor, before the next reply.")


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


class Step(BaseModel):
    """What a system did: edits in order, and the reply if there is one."""

    edits: list[MapEdits] = Field(default_factory=list)
    reply: str = ""
    notes: list[str] = Field(default_factory=list, description="Objections and cuts.")
    findings: list[Finding] = Field(default_factory=list, description="Pages the reply used.")
    explore: str = Field(default="", description="What to look for while the person reads.")
    overview: Overview | None = Field(default=None, description="From the lookout.")
    whisper: str = Field(default="", description="For the mentor, before the next reply.")


class TurnResult(BaseModel):
    """A finished turn of any system."""

    reply: str
    map: CareerMap
    calls: list[AgentCall] = Field(default_factory=list)
    reply_seconds: float = Field(default=0.0, description="Until the person can read the reply.")
    total_seconds: float = Field(default=0.0, description="Until the map is settled too.")
    notes: list[str] = Field(default_factory=list, description="Objections and cuts.")
    whisper: str = Field(default="", description="For the mentor, before the next reply.")
