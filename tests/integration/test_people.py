"""The invented people can be opened, and are kept apart from real ones."""

from __future__ import annotations

from uuid import UUID

import pytest
from httpx import ASGITransport, AsyncClient

from career_coach.api.main import create_app
from career_coach.atlas.people import people, recording
from career_coach.atlas.repo import AtlasRepo

pytestmark = pytest.mark.asyncio


@pytest.mark.parametrize("person_id", list(people()))
async def test_opening_someone_gives_their_whole_chat_and_map(
    migrated_db: str, person_id: str
) -> None:
    async with AsyncClient(
        transport=ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        opened = [(await client.post(f"/people/{person_id}")).json()["user_id"] for _ in "ab"]
        seen = (await client.get("/atlas", params={"user_id": opened[0]})).json()
    assert opened[0] != opened[1]
    assert [t["student"] for t in seen["turns"]] == people()[person_id].messages
    assert seen["map"]["branches"] and seen["map"]["reasons"]
    assert seen["session_id"]
    saved = await AtlasRepo().load(UUID(opened[0]))
    assert list(saved.map.branches) == [
        k for k, _ in recording(person_id).turns[-1].packet["map"]["branches"]
    ]
    assert await AtlasRepo().is_test(UUID(opened[0]))


async def test_an_unknown_name_is_not_found(migrated_db: str) -> None:
    async with AsyncClient(
        transport=ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        assert (await client.post("/people/nobody")).status_code == 404
