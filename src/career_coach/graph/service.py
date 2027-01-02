"""The two things a map does with the shared graph: look things up and offer its finds.

Neither may ever break a conversation, so both swallow their errors and log them.
"""

from __future__ import annotations

import asyncio
import logging
import re
from uuid import UUID

from career_coach.graph.checker import GraphChecker
from career_coach.graph.models import (
    Candidate,
    CandidateLink,
    CheckedIdea,
    CheckedLink,
    GraphCheckInput,
    GraphCheckOutput,
    Nearby,
    NodeKind,
    Offered,
    Related,
    name_key,
)
from career_coach.graph.repo import GraphRepo
from career_coach.graph.seed import seed
from career_coach.llm.factory import LLMFactory
from career_coach.memory.embeddings import EmbeddingsClient

logger = logging.getLogger("career_coach.graph")

_LOOKUP_SECONDS = 3.0
_EMBED_SECONDS = 1.5  # a slow embedder costs only the unknown wordings
_CLOSE = 0.45  # cosine distance within which an unknown wording still counts as the idea
_NEIGHBOURS = 6
_MAX_NAME = 60
# A second guard after the checker: a general name has no owner, number or contact in it.
_OWNED = re.compile(r"\b(i|me|my|mine|our|your|his|her|their)\b", re.I)
_CONTACT = re.compile(r"\d{3,}|@|https?:|www\.", re.I)


class JobGraph:
    """The shared graph as the rest of the app sees it."""

    def __init__(
        self,
        factory: LLMFactory,
        *,
        embeddings: EmbeddingsClient | None = None,
        repo: GraphRepo | None = None,
    ) -> None:
        """Build the checker; the store and the embedder can be replaced in tests."""
        self._checker = GraphChecker(factory)
        self._embeddings = embeddings or EmbeddingsClient()
        self._repo = repo or GraphRepo()

    async def related(self, names: list[str], limit: int = 20, reach: float = 0.0) -> list[Related]:
        """Work that other maps already linked to these names.

        Args:
            names: Tags, areas or jobs to start from.
            limit: The most to return.
            reach: 0 keeps to direct links; anything above also goes through a shared idea.
        """
        names = [n for n in dict.fromkeys(names) if name_key(n)]
        if not names:
            return []
        try:
            async with asyncio.timeout(_LOOKUP_SECONDS):
                starts = await self._starts(names)
                return await self._repo.related(starts, limit=limit, two_steps=reach > 0)
        except Exception:
            logger.exception("The shared graph could not be read.")
            return []

    async def offer(self, finds: list[Offered]) -> None:
        """Add what a map found, once it has passed the check."""
        try:
            await self._offer(finds)
        except Exception:
            logger.exception("Finds were not added to the shared graph.")

    async def _starts(self, names: list[str]) -> list[tuple[str, UUID]]:
        """The stored idea behind each name: the same words, or else the closest meaning."""
        known = await self._repo.known(names)
        starts = [(n, known[name_key(n)].node_id) for n in names if name_key(n) in known]
        unknown = [n for n in names if name_key(n) not in known]
        if unknown:
            try:
                async with asyncio.timeout(_EMBED_SECONDS):
                    vectors = await self._embeddings.embed_many(unknown)
            except Exception:
                logger.warning("No embeddings; using exact names only.", exc_info=True)
                return starts
            for name, vector in zip(unknown, vectors, strict=True):
                close = await self._repo.near(vector, limit=1, within=_CLOSE)
                starts += [(name, c.node_id) for c in close]
        return starts

    async def _offer(self, finds: list[Offered]) -> None:
        ideas, links = _collect(finds)
        if not ideas:
            return
        if await self._repo.empty():
            await seed(self._repo, self._embeddings)
        known = await self._repo.known(list(ideas))
        fresh = [n for n in ideas if name_key(n) not in known]
        links = await self._repo.missing(links)
        if not fresh and not links:
            return
        vectors = await self._embeddings.embed_many(fresh) if fresh else []
        near = await asyncio.gather(*(self._repo.near(v, limit=_NEIGHBOURS) for v in vectors))
        asked = GraphCheckInput(
            ideas=[
                Candidate(
                    name=n, kind=ideas[n], near=[Nearby(name=k.name, kind=k.kind) for k in close]
                )
                for n, close in zip(fresh, near, strict=True)
            ],
            links=links,
        )
        ruled = await self._checker.run(asked)
        checked, names = _passed(asked, ruled)
        names |= {n: known[name_key(n)].name for n in ideas if name_key(n) in known}
        new = [idea for idea in checked if not idea.same_as]
        if new:
            # Embedded again under the name that is stored, which may not be the one offered.
            for idea, vector in zip(
                new, await self._embeddings.embed_many([i.name for i in new]), strict=True
            ):
                idea.embedding = vector
        held = [links[n - 1] for n in dict.fromkeys(ruled.links) if 0 < n <= len(links)]
        await self._repo.save(
            checked,
            [
                CheckedLink(source=names[x.source], target=names[x.target], relation=x.relation)
                for x in held
                if x.source in names and x.target in names
            ],
        )


def _alike(one: NodeKind, other: NodeKind) -> bool:
    """Whether two kinds can be one idea. A job and your own business in it can."""
    return one == other or {one, other} == {"job", "own"}


def _collect(finds: list[Offered]) -> tuple[dict[str, NodeKind], list[CandidateLink]]:
    """Every name once with its kind, and the links the finds imply."""
    spelled: dict[str, str] = {}
    ideas: dict[str, NodeKind] = {}

    def add(name: str, kind: NodeKind) -> str:
        name = " ".join(name.split())
        if not name_key(name) or len(name) > _MAX_NAME:
            return ""
        first = spelled.setdefault(name_key(name), name)
        ideas.setdefault(first, kind)
        return first

    # The finds themselves go first, so a parent or tag of the same name keeps their kind.
    named = [(add(f.name, f.kind), f) for f in finds]
    links: dict[tuple[str, str], CandidateLink] = {}
    for target, find in named:
        if not target:
            continue
        sources = [
            (add(find.parent, "area"), "holds"),
            *((add(t, "tag"), "gives") for t in find.tags),
        ]
        for source, relation in sources:
            if source and source != target:
                links.setdefault(
                    (source, target),
                    CandidateLink.model_validate(
                        {"source": source, "target": target, "relation": relation}
                    ),
                )
    return ideas, list(links.values())


def _passed(
    asked: GraphCheckInput, ruled: GraphCheckOutput
) -> tuple[list[CheckedIdea], dict[str, str]]:
    """What may be stored, and the stored name for each name that was offered."""
    checked: list[CheckedIdea] = []
    names: dict[str, str] = {}
    taken: dict[str, str] = {}  # names this batch adds
    rulings = {r.n: r for r in ruled.ideas}
    # New ones first: an idea can be the same as one that comes later in the list.
    order = sorted(
        enumerate(asked.ideas, 1), key=lambda x: x[0] in rulings and rulings[x[0]].verdict == "same"
    )
    for n, idea in order:
        ruling = rulings.get(n)
        if ruling is None or ruling.verdict == "drop":
            continue
        name = " ".join((ruling.name or idea.name).split())
        if (
            not name_key(name)
            or len(name) > _MAX_NAME
            or _OWNED.search(name)
            or _CONTACT.search(name)
        ):
            continue
        if ruling.personal and name_key(name) == name_key(idea.name):
            continue  # personal, yet not rewritten
        same_as = ""
        if ruling.verdict == "same":
            options = {name_key(x.name): x.name for x in idea.near} | taken
            same_as = options.get(name_key(ruling.same_as), "")
            if not same_as:
                continue
            kinds = {name_key(x.name): x.kind for x in idea.near}
            kinds |= {name_key(x.name): x.kind for x in checked}
            if not _alike(idea.kind, kinds[name_key(same_as)]):
                same_as = ""  # a field and a job inside it stay two ideas
        names[idea.name] = name
        if name_key(name) in taken:
            continue
        taken[name_key(name)] = name
        about = "" if same_as or _CONTACT.search(ruling.about) else ruling.about.strip()
        checked.append(CheckedIdea(name=name, kind=idea.kind, about=about, same_as=same_as))
    return checked, names
