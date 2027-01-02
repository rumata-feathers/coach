"""Typed contracts for the career atlas.

The map is the shared memory. Agents never rewrite it: they send :class:`MapEdits`,
and :meth:`CareerMap.apply` adds and corrects. Nothing is ever removed, and words put
in the person's mouth are dropped when they never said them.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal, TypeVar

from pydantic import (
    BaseModel,
    BeforeValidator,
    Field,
    computed_field,
    field_validator,
    model_validator,
)

from career_coach.graph import Related
from career_coach.models.agent_io import Finding

BranchKind = Literal["area", "job", "own"]
Standing = Literal["said", "hunch", "wrong"]
Liking = Literal["more", "less"]
Side = Literal["pull", "push", "fact"]
Role = Literal["listener", "mapper", "voice"]
ItemT = TypeVar("ItemT")
# How maps saved before v5, and models that answer in words, map to the 0 to 5 scale.
_WORDS = {"strong": 5, "possible": 3, "unsure": None, "poor": 1}


def _rated(value: Any) -> int | None:
    """Whatever a model or an older map says about fit, as 0 to 5 or None."""
    if isinstance(value, str):
        value = _WORDS.get(value, value)
    try:
        return None if value is None else max(0, min(5, round(float(value))))
    except (TypeError, ValueError, OverflowError):
        return None


Fit = Annotated[int | None, BeforeValidator(_rated)]


def slug(name: str) -> str:
    """The key a name is stored under, so small differences in spelling still match."""
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


_FILLER = {"a", "and", "for", "in", "my", "of", "own", "small", "the", "your"}


def gist(name: str) -> frozenset[str]:
    """What a name is about, so that two wordings of one thing match.

    The first letters are enough to see that "statistics" and "statistician" belong together.
    """
    words = [w for w in slug(name).split("-") if w not in _FILLER]
    return frozenset(w.rstrip("s")[:6] for w in words) or frozenset({slug(name)})


# Buttons on the page that send a ready-made message. Curiosity is not liking, and the
# words are ours, so they are never quoted as the person's own.
_READY_MADE = re.compile(
    r"^(?:I answered a few things about me on the map\. What does that change\?|Show me more in .+\.|Tell me about .+\. Why me\?|What is a day like in .+\?"
    r"|What else is like .+\?|What other work is made of .+\?"
    r"|.+: what (?:is a day like|else is like it)\?)$"
)
_HUBS = {"pull": "What pulls you", "push": "What puts you off", "fact": "Your situation"}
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
    picked: bool = Field(default=False, description="They confirmed it with a tap.")
    under: str = Field(default="", description="The reason it grew from, on the map of them.")


class Branch(BaseModel):
    """A kind of work, a job, or something of their own to start."""

    name: str = Field(..., min_length=1)
    kind: BranchKind = "job"
    parent: str = Field(default="", description="Name of the area it belongs to.")
    because: list[str] = Field(default_factory=list, description="Names of reasons it serves.")
    fit: Fit = Field(default=None, description="0 to 5; None until we can tell.")
    why: str = Field(default="", description="One line on why it is, or is not, for them.")
    doubt: str = Field(default="", description="The best argument against it for them.")
    liked_with: str = Field(default="", description="Their words when they said they like it.")
    refused_with: str = Field(default="", description="Their words when they turned it down.")
    merges: list[str] = Field(
        default_factory=list, description="Names of branches that are the same as this one."
    )
    liking: Liking | None = Field(default=None, description="Their own tap: more or less.")
    guess: int | None = Field(default=None, description="Our score, rounded, when they tapped.")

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


class Offer(BaseModel):
    """Something that could be true of them, which they can answer with a tap."""

    name: str = Field(..., min_length=1, description="Two to four plain words.")
    reading: str = Field(default="", description="The full statement, written to them.")
    side: Side = "pull"
    under: str = Field(default="", description="The reason it grew from.")
    refused: bool = Field(default=False, description="They said it is not them.")

    @field_validator("side", mode="before")
    @classmethod
    def _known_side(cls, value: Any) -> Any:
        return value if value in ("pull", "push", "fact") else "pull"


class CareerMap(BaseModel):
    """Everything understood and opened so far."""

    facts: list[str] = Field(default_factory=list)
    reasons: dict[str, Reason] = Field(default_factory=dict)
    branches: dict[str, Branch] = Field(default_factory=dict)
    offers: dict[str, Offer] = Field(default_factory=dict, description="Open, or turned down.")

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
            picked = new.standing != "wrong" and any(old.picked for old in olds)
            standing: Standing = new.standing
            if standing != "wrong" and not (standing == "said" and quotes):
                standing = "said" if picked else "hunch"
            under = next((old.under for old in olds if old.under), "")
            reasons[key] = new.model_copy(
                update={
                    "quotes": quotes,
                    "standing": standing,
                    "merges": [],
                    "picked": picked,
                    "under": under,
                }
            )
            _rename(branches, {slug(n) for n in new.merges}, new.name, "because")
        for branch in edits.branches:
            olds_b = _take(branches, [branch.name, *branch.merges])
            # A tap is theirs alone: no agent can make one or undo one.
            merged = branch.model_copy(update={"liking": None, "guess": None})
            previous: list[Branch | None] = [*olds_b] or [None]
            for old in previous:
                merged = _merge(old, merged, real)
            branches[slug(branch.name)] = merged.model_copy(update={"merges": []})
            _rename(branches, {slug(n) for n in branch.merges}, branch.name, "parent")
        return self.model_copy(update={"facts": facts, "reasons": reasons, "branches": branches})

    @computed_field  # type: ignore[prop-decorator]
    @property
    def scores(self) -> dict[str, float]:
        """How well each rated branch suits them now, 0 to 5 (docs/atlas.md).

        The agents' fit is where it starts. What the person has told us moves it: their own
        tap decides, taps on similar branches pull it along, and the reasons it rests on count
        by how sure we are of them. No model is asked, so the map answers a tap at once.
        """
        taps = {k: b for k, b in self.branches.items() if b.liking}
        found: dict[str, float] = {}
        for key, branch in self.branches.items():
            if branch.liking:
                found[key] = _tapped(branch)
            elif branch.fit is not None:
                pull = sum(
                    (1 if t.liking == "more" else -1) * _likeness(branch, t) for t in taps.values()
                )
                score = branch.fit + max(-1.5, min(1.5, pull)) + self._footing(branch)
                score = max(0.0, min(5.0, score))
                found[key] = round(min(score, 1.0) if branch.refused_with else score, 2)
        return found

    def _footing(self, branch: Branch) -> float:
        """What the reasons under a branch are worth.

        Work that serves several sure reasons beats work that serves one; wrong ones sink it.
        """
        under = [r for n in branch.because if (r := self.reasons.get(slug(n)))]
        if under and all(r.standing == "wrong" for r in under):
            return -2.0
        worth = sum({"said": 1.0, "hunch": 0.5, "wrong": 0.0}[r.standing] for r in under)
        return max(-0.5, min(0.5, (worth - 2) / 2)) if under else 0.0

    def liked(self, page_key: str, liking: Liking | None) -> CareerMap:
        """A new map where they tapped more or less on a branch, or took the tap back."""
        key = page_key.partition(":")[2]
        branch = self.branches.get(key)
        if branch is None:
            return self
        score = self.scores.get(key)
        guess = branch.guess if branch.liking else None if score is None else round(score)
        update = {"liking": liking, "guess": guess if liking else None}
        return self.model_copy(
            update={"branches": {**self.branches, key: branch.model_copy(update=update)}}
        )

    def unknown(self, labels: list[str]) -> MapEdits:
        """The facts among ``labels`` that the map does not have yet, in any wording."""
        seen = {gist(f) for f in self.facts}
        fresh = {gist(n): n for n in reversed(labels) if gist(n) not in seen}
        return MapEdits(facts=list(reversed(fresh.values())))

    def apply_all(self, edits: list[MapEdits], said: str) -> CareerMap:
        """Merge several agents' edits, in order."""
        drawn = self
        for one in edits:
            drawn = drawn.apply(one, said)
        return drawn

    def called(self, key: str) -> str:
        """The name behind a page key such as ``b:live-events``; empty when it is not there."""
        kind, _, rest = key.partition(":")
        if kind == "h":
            return _HUBS.get(rest, "")
        found = (
            self.branches.get(rest)
            if kind == "b"
            else self.reasons.get(rest)
            if kind == "r"
            else self.offers.get(rest)
            if kind == "o"
            else None
        )
        return found.name if found else ""

    def grown_from(self, key: str, branches: list[Branch]) -> CareerMap:
        """A new map with ``branches`` hanging from the blob they were grown from.

        Only new ones are taken: a tap must not rewrite what was worked out in the chat.
        """
        name = self.called(key)
        new: list[Branch] = []
        seen = {gist(b.name) for b in self.branches.values()}
        for branch in branches:
            if gist(branch.name) in seen:
                continue
            seen.add(gist(branch.name))
            update: dict[str, Any] = {"merges": [], "liked_with": "", "refused_with": ""}
            if key.startswith("b:"):
                update["parent"] = name
            elif name not in branch.because:
                update["because"] = [name, *branch.because]
            new.append(branch.model_copy(update=update))
        return self.apply(MapEdits(branches=new), "")

    def offering(self, offers: list[Offer], key: str) -> CareerMap:
        """A new map with ``offers`` open around ``key``, leaving out what is already known."""
        kind, _, rest = key.partition(":")
        under = self.called(key) if kind != "h" else ""
        known = {*self.offers, *self.reasons, *map(slug, self.facts)}
        fixed: dict[str, Any] = {"refused": False, "under": under}
        if kind == "h":
            fixed["side"] = rest
        new = {slug(o.name): o.model_copy(update=fixed) for o in offers}
        fresh = {key: o for key, o in new.items() if key not in known}
        return self.model_copy(update={"offers": {**self.offers, **fresh}})

    def answered(self, page_key: str, yes: bool) -> CareerMap:
        """A new map where they said yes or no to an offer, or to a reading of ours."""
        key = page_key.partition(":")[2]
        offers, reasons, facts = dict(self.offers), dict(self.reasons), list(self.facts)
        if key in offers and not yes:
            offers[key] = offers[key].model_copy(update={"refused": True})
        elif key in offers:
            taken = offers.pop(key)
            if taken.side == "fact":
                facts.append(taken.reading or taken.name)
            else:
                reasons[key] = Reason(
                    name=taken.name,
                    reading=taken.reading,
                    standing="said",
                    pulls=taken.side == "pull",
                    picked=True,
                    under=taken.under,
                )
        elif key in reasons:
            standing: Standing = "said" if yes else "wrong"
            reasons[key] = reasons[key].model_copy(update={"standing": standing, "picked": yes})
        return self.model_copy(update={"offers": offers, "reasons": reasons, "facts": facts})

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


def _tapped(branch: Branch) -> float:
    """What their own tap makes of a branch."""
    fit = next((f for f in (branch.guess, branch.fit) if f is not None), 3)
    if branch.liking == "more":
        return 5.0 if fit >= 4 else 4.0
    return 1.0 if fit >= 3 else 0.0


def _likeness(one: Branch, other: Branch) -> float:
    """How much a tap on ``other`` says about ``one``, up to 0.7: mostly what shares its area.

    Turning down one job is no verdict on the reasons behind it, so those count for little
    until several taps point the same way.
    """
    near = {slug(one.name), slug(one.parent)} & {slug(other.name), slug(other.parent)} - {""}
    mine, theirs = set(map(slug, one.because)), set(map(slug, other.because))
    shared = len(mine & theirs) / len(mine | theirs) if mine | theirs else 0.0
    return 0.5 * bool(near) + 0.2 * shared


def _merge(old: Branch | None, new: Branch, real: Any) -> Branch:
    """Keep what they told us about a branch; only their own words can turn it down."""
    liked = new.liked_with if real(new.liked_with) else ""
    refused = new.refused_with if real(new.refused_with) else ""
    if old:
        refused = refused or ("" if liked and liked != old.liked_with else old.refused_with)
        liked = liked or old.liked_with
    fit = new.fit
    if fit is None and old:
        fit = old.fit
    if refused:
        fit = min(fit or 0, 1)
    elif liked and fit is not None:
        fit = fit if fit > 1 else max(old.fit or 3 if old else 3, 2)
    update: dict[str, Any] = {"liked_with": liked, "refused_with": refused, "fit": fit}
    if old and old.liking:
        update |= {"liking": old.liking, "guess": old.guess}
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
    about: str = Field(default="", description="Name of the blob they selected; empty for all.")
    known: list[Related] = Field(default_factory=list, description="From the shared graph.")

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
    passed: str = Field(default="", description="Questions of ours they left unanswered.")

    @field_validator("corner", "elsewhere", "passed", mode="before")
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
    reach: float = Field(default=0.5, ge=0, le=1, description="How far to branch: 0 close, 1 wide.")
    tapped: bool = Field(default=False, description="They opened a blob and wrote nothing.")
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


class Sprouted(BaseModel):
    """New branches grown from one blob at a tap, still open."""

    branches: list[Branch] = Field(default_factory=list)


class Offered(BaseModel):
    """Things they might say about themselves, for them to answer with a tap."""

    offers: list[Offer] = Field(default_factory=list)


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


class Verdict(BaseModel):
    """What the devil's advocate makes of one proposed branch."""

    name: str
    same_as: str = Field(default="", description="Name of the branch it repeats, if it does.")
    fit: Fit = None
    doubt: str = ""

    @field_validator("same_as", "doubt", mode="before")
    @classmethod
    def _null_is_empty(cls, value: Any) -> Any:
        return "" if value is None else value


class Judged(BaseModel):
    """The advocate's case: how well each proposal holds up, and what is missing."""

    verdicts: list[Verdict] = Field(default_factory=list)
    missing: list[Branch] = Field(default_factory=list)
    whisper: str = Field(default="", description="For the mentor, before the next reply.")

    def settle(self, proposed: MapEdits, known: CareerMap) -> MapEdits:
        """The proposals as they go on the map.

        The advocate lowers a fit and adds a catch: what suits them less sits further out. It
        keeps a new branch off the map only when the same thing is there already, or when it
        would wear them out.
        """
        about = {slug(v.name): v for v in self.verdicts}
        names = {slug(b.name) for b in proposed.branches}
        seen = {gist(b.name) for b in known.branches.values()}
        kept: list[Branch] = []
        dropped: set[str] = set()
        for branch in proposed.branches:
            key = slug(branch.name)
            if key not in known.branches and gist(branch.name) in seen:
                dropped.add(key)
                continue
            seen.add(gist(branch.name))
            verdict = about.get(key)
            if verdict is None:
                kept.append(branch)
                continue
            twin = slug(verdict.same_as)
            repeat = twin != key and (
                twin in known.branches or (twin in names and twin not in dropped)
            )
            hopeless = verdict.fit is not None and verdict.fit <= 1
            if key not in known.branches and (repeat or hopeless):
                dropped.add(key)
                continue
            fit = branch.fit if verdict.fit is None else verdict.fit
            doubt = verdict.doubt or branch.doubt
            kept.append(branch.model_copy(update={"fit": fit, "doubt": doubt}))
        new = [b for b in self.missing if gist(b.name) not in seen and slug(b.name) not in names]
        return proposed.model_copy(update={"branches": [*kept, *new]})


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
