"""Reads and writes the shared graph's tables (migrations/009_job_graph.sql)."""

from __future__ import annotations

import json
from uuid import UUID, uuid4

import numpy as np

from career_coach.db import get_pool
from career_coach.graph.models import (
    CandidateLink,
    CheckedIdea,
    CheckedLink,
    KnownName,
    Related,
    name_key,
)

# One writer at a time, so two people finding the same thing make one node.
_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended('job_graph', 0))"

# Each step crosses one link in either direction. Starts are the nodes asked about, or the
# ones closest in meaning when the exact words are unknown.
_RELATED = """
    WITH asked AS (
        SELECT * FROM unnest($1::text[], $2::uuid[]) AS a(start, node_id)
    ), edges AS (
        SELECT from_id AS a, to_id AS b FROM graph_links
        UNION ALL
        SELECT to_id, from_id FROM graph_links
    ), one AS (
        SELECT asked.start, asked.node_id AS origin, edges.b AS node_id
        FROM asked JOIN edges ON edges.a = asked.node_id
    ), found AS (
        SELECT start, node_id, NULL::uuid AS middle FROM one
        UNION ALL
        SELECT one.start, edges.b, one.node_id
        FROM one JOIN edges ON edges.a = one.node_id
        WHERE $3 AND edges.b <> one.origin
    ), ranked AS (
        SELECT node_id, count(DISTINCT start) AS starts, bool_or(middle IS NULL) AS direct,
               (array_agg(start ORDER BY middle IS NOT NULL, random()))[1] AS start,
               (array_agg(middle ORDER BY middle IS NOT NULL, random()))[1] AS middle
        FROM found
        WHERE node_id NOT IN (SELECT node_id FROM asked)
        GROUP BY node_id
    )
    SELECT n.name, n.kind, n.about, r.start,
           CASE WHEN r.direct THEN '' ELSE m.name END AS through,
           ARRAY(
               SELECT t.name FROM graph_links l JOIN graph_nodes t ON t.node_id = l.from_id
               WHERE l.to_id = n.node_id AND l.relation = 'gives' ORDER BY t.name
           ) AS tags
    FROM ranked r
    JOIN graph_nodes n ON n.node_id = r.node_id
    LEFT JOIN graph_nodes m ON m.node_id = r.middle
    WHERE n.kind <> 'tag'
    ORDER BY r.direct DESC, r.starts DESC, random()
    LIMIT $4
"""


class GraphRepo:
    """The shared graph in Postgres."""

    async def known(self, names: list[str]) -> dict[str, KnownName]:
        """Stored ideas by the key of each given name, for the names the graph has."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT g.key, n.node_id, n.name, n.kind FROM graph_names g
                JOIN graph_nodes n USING (node_id) WHERE g.key = ANY($1::text[])
                """,
                [name_key(n) for n in names],
            )
        return {
            r["key"]: KnownName(node_id=r["node_id"], name=r["name"], kind=r["kind"]) for r in rows
        }

    async def missing(self, links: list[CandidateLink]) -> list[CandidateLink]:
        """The links the graph does not have yet, so no link is checked twice once it is in."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT i - 1 AS i FROM unnest($1::text[], $2::text[], $3::text[])
                    WITH ORDINALITY AS x(source, target, relation, i)
                WHERE NOT EXISTS (
                    SELECT 1 FROM graph_links l
                    JOIN graph_names a ON a.node_id = l.from_id AND a.key = x.source
                    JOIN graph_names b ON b.node_id = l.to_id AND b.key = x.target
                    WHERE l.relation = x.relation
                ) ORDER BY i
                """,
                [name_key(x.source) for x in links],
                [name_key(x.target) for x in links],
                [x.relation for x in links],
            )
        return [links[r["i"]] for r in rows]

    async def near(
        self, embeddings: list[list[float]], *, limit: int, within: float = 2.0
    ) -> list[list[KnownName]]:
        """For each vector, the stored ideas closest in meaning, nearest first.

        One query on one connection: the live database allows few connections, and every
        chat shares them. ``within`` is a cosine distance.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT q.i, n.node_id, n.name, n.kind
                FROM unnest($1::text[]) WITH ORDINALITY AS q(vec, i)
                CROSS JOIN LATERAL (
                    SELECT node_id, name, kind, embedding <=> q.vec::vector AS distance
                    FROM graph_nodes ORDER BY distance LIMIT $2
                ) n
                WHERE n.distance < $3
                ORDER BY q.i, n.distance
                """,
                [json.dumps(e) for e in embeddings],
                limit,
                within,
            )
        found: list[list[KnownName]] = [[] for _ in embeddings]
        for r in rows:
            found[r["i"] - 1].append(
                KnownName(node_id=r["node_id"], name=r["name"], kind=r["kind"])
            )
        return found

    async def related(
        self, starts: list[tuple[str, UUID]], *, limit: int, two_steps: bool
    ) -> list[Related]:
        """Work linked to the starts: direct links first, then what several starts share."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                _RELATED, [s for s, _ in starts], [n for _, n in starts], two_steps, limit
            )
        return [Related.model_validate(dict(r)) for r in rows]

    async def empty(self) -> bool:
        """Whether nothing is stored yet."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            return not await conn.fetchval("SELECT EXISTS (SELECT 1 FROM graph_nodes)")

    async def stock(self, ideas: list[CheckedIdea], links: list[CheckedLink]) -> None:
        """Fill an empty graph in a few round trips. Does nothing once it holds anything."""
        ids = {name_key(i.name): uuid4() for i in ideas}
        pool = await get_pool()
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(_LOCK)
            if await conn.fetchval("SELECT EXISTS (SELECT 1 FROM graph_nodes)"):
                return
            await conn.executemany(
                """
                INSERT INTO graph_nodes (node_id, name, kind, about, embedding)
                VALUES ($1, $2, $3, $4, $5)
                """,
                [
                    (
                        ids[name_key(i.name)],
                        i.name,
                        i.kind,
                        i.about,
                        np.array(i.embedding, dtype=np.float32),
                    )
                    for i in ideas
                ],
            )
            await conn.executemany("INSERT INTO graph_names VALUES ($1, $2)", list(ids.items()))
            await conn.executemany(
                "INSERT INTO graph_links VALUES ($1, $2, $3) ON CONFLICT DO NOTHING",
                [(ids[name_key(x.source)], ids[name_key(x.target)], x.relation) for x in links],
            )

    async def save(self, ideas: list[CheckedIdea], links: list[CheckedLink]) -> None:
        """Store what passed the check. A name that is already there keeps its node."""
        pool = await get_pool()
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(_LOCK)
            for idea in ideas:
                key = name_key(idea.name)
                node = await conn.fetchval(
                    "SELECT node_id FROM graph_names WHERE key = ANY($1::text[]) LIMIT 1",
                    [key, name_key(idea.same_as)] if idea.same_as else [key],
                )
                if node is None:
                    node = await conn.fetchval(
                        """
                        INSERT INTO graph_nodes (name, kind, about, embedding)
                        VALUES ($1, $2, $3, $4) RETURNING node_id
                        """,
                        idea.name,
                        idea.kind,
                        idea.about,
                        np.array(idea.embedding, dtype=np.float32),
                    )
                await conn.execute(
                    "INSERT INTO graph_names VALUES ($1, $2) ON CONFLICT DO NOTHING", key, node
                )
            for link in links:
                await conn.execute(
                    """
                    INSERT INTO graph_links (from_id, to_id, relation)
                    SELECT a.node_id, b.node_id, $3 FROM graph_names a, graph_names b
                    WHERE a.key = $1 AND b.key = $2 AND a.node_id <> b.node_id
                    ON CONFLICT DO NOTHING
                    """,
                    name_key(link.source),
                    name_key(link.target),
                    link.relation,
                )
