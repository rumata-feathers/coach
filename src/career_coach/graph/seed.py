"""The graph's starting stock: the fields and jobs of ``kb/career_map.yaml``.

Without it the first finds would have nothing to attach to or be compared with.
"""

from __future__ import annotations

import asyncio

from career_coach.graph.models import CheckedIdea, CheckedLink, name_key
from career_coach.graph.repo import GraphRepo
from career_coach.kb.career_map import load_career_map
from career_coach.memory.embeddings import EmbeddingsClient

_BATCH = 64


async def seed(repo: GraphRepo, embeddings: EmbeddingsClient) -> None:
    """Fill an empty graph. Safe to call twice: only the first one writes."""
    ideas: dict[str, CheckedIdea] = {}
    links: list[CheckedLink] = []
    for field, routes in load_career_map().items():
        ideas.setdefault(name_key(field), CheckedIdea(name=field, kind="area"))
        for route in routes:
            kind = "own" if route.kind in ("own", "solo") else "job"
            idea = CheckedIdea.model_validate(
                {"name": route.name, "kind": kind, "about": route.line}
            )
            ideas.setdefault(name_key(route.name), idea)
            links.append(CheckedLink(source=field, target=route.name, relation="holds"))
    stock = list(ideas.values())
    batches = [stock[i : i + _BATCH] for i in range(0, len(stock), _BATCH)]
    vectors = await asyncio.gather(*(embeddings.embed_many([i.name for i in b]) for b in batches))
    for idea, vector in zip(stock, (v for batch in vectors for v in batch), strict=True):
        idea.embedding = vector
    await repo.stock(stock, links)
