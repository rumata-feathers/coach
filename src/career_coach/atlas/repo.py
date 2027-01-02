"""Saves the career map with the turns, so it lasts between chats (docs/atlas.md).

The map lives in ``turns.intent_packet`` of the person's newest atlas turn: no table
changes. Every write merges edits into the newest map under a lock, because scouts may
still be adding branches when the next message arrives.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any
from uuid import UUID

from pydantic import BaseModel, Field

from career_coach.atlas.models import CareerMap, MapEdits
from career_coach.db import get_pool

FLOW = "atlas"
_ORDERED = ("reasons", "branches", "offers")

_LATEST = """
    SELECT turn_id, session_id, intent_packet FROM turns
    WHERE user_id = $1 AND flow_used = $2 AND intent_packet ? 'map'
    ORDER BY created_at DESC LIMIT 1
"""
_NEWEST = """
    SELECT turn_id FROM turns WHERE user_id = $1 AND flow_used = $2
    ORDER BY created_at DESC LIMIT 1
"""
# Held until the transaction ends, one person at a time.
_LOCK = "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))"


class SavedAtlas(BaseModel):
    """What we keep about a person between messages."""

    map: CareerMap = Field(default_factory=CareerMap)
    added: list[str] = Field(default_factory=list, description="Notes from a CV.")
    whisper: str = Field(default="", description="The advocate's note for the next reply.")
    session_id: UUID | None = None


class AtlasRepo:
    """Reads and grows the saved map."""

    async def load(self, user_id: UUID) -> SavedAtlas:
        """The newest map, or an empty one."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            return _saved(await conn.fetchrow(_LATEST, user_id, FLOW))

    async def grow(
        self, user_id: UUID, edits: list[MapEdits], said: str, *, whisper: str = ""
    ) -> CareerMap:
        """Merge ``edits`` into the newest map, and leave ``whisper`` for the next reply."""
        return await self.change(user_id, lambda m: m.apply_all(edits, said), whisper=whisper)

    async def change(
        self,
        user_id: UUID,
        change: Callable[[CareerMap], CareerMap],
        *,
        whisper: str | None = None,
    ) -> CareerMap:
        """Change the newest map and keep it with the newest turn.

        ``whisper=None`` leaves the advocate's note as it is. A turn is saved without a map, so the map it gets here includes whatever was
        found for the turn before while the person was typing.
        """
        pool = await get_pool()
        async with pool.acquire() as conn, conn.transaction():
            await conn.execute(_LOCK, str(user_id))
            saved = _saved(await conn.fetchrow(_LATEST, user_id, FLOW))
            drawn = change(saved.map)
            await conn.execute(
                """
                UPDATE turns SET intent_packet = COALESCE(intent_packet, '{}'::jsonb) || $2::jsonb
                WHERE turn_id = $1
                """,
                await conn.fetchval(_NEWEST, user_id, FLOW),
                {"map": _packed(drawn), "whisper": saved.whisper if whisper is None else whisper},
            )
        return drawn

    async def is_test(self, user_id: UUID) -> bool:
        """Whether this is an invented person, who must not teach the shared graph."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            return bool(
                await conn.fetchval("SELECT is_test FROM users WHERE user_id = $1", user_id)
            )

    async def chat(self, session_id: UUID, limit: int = 30) -> list[dict[str, Any]]:
        """The last messages of a chat, oldest first, to show again after a reload."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT user_message, assistant_message, intent_packet->'citations' AS citations,
                       intent_packet->>'about' AS about
                FROM turns WHERE session_id = $1 AND flow_used = $2
                ORDER BY turn_index DESC LIMIT $3
                """,
                session_id,
                FLOW,
                limit,
            )
        return [
            {
                "student": r["user_message"],
                "mentor": r["assistant_message"],
                "citations": r["citations"] or [],
                "about": r["about"] or "",
            }
            for r in reversed(rows)
        ]


def _packed(drawn: CareerMap) -> dict[str, Any]:
    """Pairs instead of objects: jsonb forgets the order of keys, and ours is oldest first."""
    data = drawn.model_dump(exclude={"scores"})
    return {**data, **{k: list(data[k].items()) for k in _ORDERED}}


def _saved(row: Any) -> SavedAtlas:
    if row is None:
        return SavedAtlas()
    packet = row["intent_packet"] or {}
    data = packet.get("map") or {}
    return SavedAtlas(
        map=CareerMap.model_validate({**data, **{k: dict(data.get(k) or []) for k in _ORDERED}}),
        added=packet.get("added") or [],
        whisper=packet.get("whisper") or "",
        session_id=row["session_id"],
    )
