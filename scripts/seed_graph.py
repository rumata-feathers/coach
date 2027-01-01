"""Load the career map's fields and jobs into the shared graph (docs/job_graph.md).

Safe to run again: names that are already there are kept. Makes embedding calls only.

Usage: ``uv run python scripts/seed_graph.py``
"""

from __future__ import annotations

import asyncio

from career_coach.db import close_pool
from career_coach.graph.models import CheckedIdea, CheckedLink
from career_coach.graph.repo import GraphRepo
from career_coach.kb.career_map import load_career_map
from career_coach.memory.embeddings import EmbeddingsClient

_BATCH = 64


async def seed() -> int:
    """Store every field and job that is missing, and return how many were offered."""
    ideas: list[CheckedIdea] = []
    links: list[CheckedLink] = []
    for field, routes in load_career_map().items():
        ideas.append(CheckedIdea(name=field, kind="area"))
        for route in routes:
            kind = "own" if route.kind in ("own", "solo") else "job"
            ideas.append(CheckedIdea(name=route.name, kind=kind, about=route.line))
            links.append(CheckedLink(source=field, target=route.name, relation="holds"))
    embeddings = EmbeddingsClient()
    for start in range(0, len(ideas), _BATCH):
        batch = ideas[start : start + _BATCH]
        for idea, vector in zip(
            batch, await embeddings.embed_many([i.name for i in batch]), strict=True
        ):
            idea.embedding = vector
    await GraphRepo().save(ideas, links)
    return len(ideas)


async def _main() -> None:
    print(f"Offered {await seed()} names.")
    await close_pool()


if __name__ == "__main__":
    asyncio.run(_main())
