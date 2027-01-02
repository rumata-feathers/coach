"""The shared graph against a real Postgres."""

from __future__ import annotations

from unittest.mock import AsyncMock

import asyncpg
import pytest

from career_coach.graph import JobGraph
from career_coach.graph.models import CandidateLink, CheckedIdea, CheckedLink
from career_coach.graph.repo import GraphRepo
from career_coach.graph.seed import seed
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient

pytestmark = pytest.mark.asyncio


def _factory() -> LLMFactory:
    factory = LLMFactory()
    factory.register_client("huggingface", MockLLMClient())
    return factory


def _vector(axis: int) -> list[float]:
    return [1.0 if i == axis else 0.0 for i in range(384)]


def _idea(name: str, kind: str, axis: int, same_as: str = "") -> CheckedIdea:
    return CheckedIdea.model_validate(
        {"name": name, "kind": kind, "embedding": _vector(axis), "same_as": same_as}
    )


def _link(source: str, target: str, relation: str) -> CheckedLink:
    return CheckedLink.model_validate({"source": source, "target": target, "relation": relation})


async def test_finds_are_merged_linked_and_found_again(
    migrated_db: str, db_conn: asyncpg.Connection
) -> None:
    await db_conn.execute("TRUNCATE graph_nodes CASCADE")
    repo = GraphRepo()
    await repo.save(
        [
            _idea("Buying assets", "tag", 0),
            _idea("Property investing", "area", 1),
            _idea("Tax liens", "own", 2),
            _idea("Land banking", "own", 3),
        ],
        [
            _link("Property investing", "Tax liens", "holds"),
            _link("Buying assets", "Tax liens", "gives"),
            _link("Buying assets", "Land banking", "gives"),
        ],
    )
    # Another person's map finds the same thing in other words.
    await repo.save(
        [_idea("Tax lien investor", "own", 2, same_as="Tax liens"), _idea("Auctioneer", "job", 4)],
        [_link("Buying assets", "tax lien investor", "gives")],
    )
    assert await db_conn.fetchval("SELECT count(*) FROM graph_nodes") == 5
    assert await db_conn.fetchval("SELECT count(*) FROM graph_links") == 3

    embeddings = AsyncMock()
    embeddings.embed_many.return_value = [_vector(0)]
    graph = JobGraph(_factory(), embeddings=embeddings)
    direct = await graph.related(["Tax lien investor"])
    assert [(r.name, r.through) for r in direct] == [("Property investing", "")]
    wider = {r.name: r for r in await graph.related(["Tax lien investor"], reach=0.5)}
    assert wider["Land banking"].through == "Buying assets"
    assert wider["Land banking"].tags == ["Buying assets"]

    meant = await graph.related(["Owning big things"])  # unknown words, close in meaning
    assert {r.name for r in meant} == {"Tax liens", "Land banking"}
    assert {r.start for r in meant} == {"Owning big things"}

    links = [
        CandidateLink(source="Buying assets", target="tax lien investor", relation="gives"),
        CandidateLink(source="Buying assets", target="Auctioneer", relation="gives"),
    ]
    assert await repo.missing(links) == links[1:]


async def test_an_empty_graph_is_stocked_once(
    migrated_db: str, db_conn: asyncpg.Connection
) -> None:
    await db_conn.execute("TRUNCATE graph_nodes CASCADE")
    repo, embeddings = GraphRepo(), AsyncMock()
    embeddings.embed_many.side_effect = lambda names: [_vector(0) for _ in names]
    assert await repo.empty()
    await seed(repo, embeddings)
    stocked = await db_conn.fetchval("SELECT count(*) FROM graph_nodes")
    await seed(repo, embeddings)
    assert stocked == await db_conn.fetchval("SELECT count(*) FROM graph_nodes") > 300
    fields = await JobGraph(_factory(), embeddings=embeddings).related(["Finance"], limit=5)
    assert len(fields) == 5
    await db_conn.execute("TRUNCATE graph_nodes CASCADE")


async def test_only_the_server_can_read_the_graph(db_conn: asyncpg.Connection) -> None:
    rows = await db_conn.fetch(
        "SELECT relrowsecurity FROM pg_class WHERE relname = ANY($1::text[])",
        ["graph_nodes", "graph_names", "graph_links"],
    )
    assert [r["relrowsecurity"] for r in rows] == [True] * 3
