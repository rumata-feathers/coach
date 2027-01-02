"""The saved map against a real Postgres."""

from __future__ import annotations

from uuid import UUID

import pytest

from career_coach.atlas.models import Branch, MapEdits
from career_coach.atlas.repo import FLOW, AtlasRepo
from career_coach.db import get_pool
from career_coach.memory.episodic import EpisodicRepo

pytestmark = pytest.mark.asyncio


def _edits(name: str) -> list[MapEdits]:
    return [MapEdits(branches=[Branch(name=name, kind="job")])]


async def test_branches_found_late_survive_the_next_message(migrated_db: str) -> None:
    """Turn 1's branches arrive while turn 2 is being answered; both must stay."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        uid: UUID = await conn.fetchval(
            "INSERT INTO users (display_name, is_test) VALUES ('atlas', TRUE) RETURNING user_id"
        )
    repo, episodic = AtlasRepo(), EpisodicRepo()
    session = await episodic.create_session(uid)

    async def turn(text: str) -> None:
        await episodic.save_turn(
            session_id=session.session_id,
            user_id=uid,
            user_message=text,
            assistant_message="ok",
            intent_packet={"added": ["CV note"]},
            flow_used=FLOW,
            critic_verdicts=None,
            tokens_used=None,
        )

    assert (await repo.load(uid)).map.branches == {}
    await turn("one")
    await repo.grow(uid, _edits("First"), "one")
    await turn("two")
    await repo.grow(uid, _edits("Late"), "one", whisper="Look again.")
    await repo.grow(uid, _edits("Second"), "two", whisper="Later note.")
    saved = await repo.load(uid)
    assert list(saved.map.branches) == ["first", "late", "second"]
    assert saved.whisper == "Later note."
    assert saved.added == ["CV note"]
    assert saved.session_id == session.session_id
    assert [t["student"] for t in await repo.chat(session.session_id)] == ["one", "two"]
    await repo.change(uid, lambda m: m.answered("r:none", True))
    assert (await repo.load(uid)).whisper == "Later note."
