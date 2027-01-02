"""Invented people whose chat has already begun, to test the map from there (docs/atlas.md).

Each is a story with the answer a good map should find, and a chat recorded once with the real
system. Opening one copies the recording to a new test user, so every try starts the same.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import UUID

import yaml
from pydantic import BaseModel, Field, TypeAdapter

from career_coach.atlas.repo import FLOW
from career_coach.db import get_pool

FOLDER = Path(__file__).resolve().parents[3] / "config" / "people"


class Answer(BaseModel):
    """What the map should have found. For whoever judges it; the coach never sees this."""

    drives: str
    should_open: list[str]
    trap: str


class Person(BaseModel):
    """An invented person and what they write."""

    id: str
    name: str
    age: int
    story: str
    answer: Answer
    messages: list[str] = Field(..., min_length=1)


class RecordedTurn(BaseModel):
    """One message and everything that was saved with its reply."""

    student: str
    mentor: str
    packet: dict[str, Any]


class Recording(BaseModel):
    """A chat as the real system answered it."""

    version: str = Field(..., description="The version of the map that answered.")
    turns: list[RecordedTurn] = Field(default_factory=list)


@lru_cache
def people() -> dict[str, Person]:
    """Everyone who can be opened, by id."""
    raw = yaml.safe_load((FOLDER / "people.yaml").read_text(encoding="utf-8"))
    return {p.id: p for p in TypeAdapter(list[Person]).validate_python(raw)}


def recording(person_id: str) -> Recording:
    """The recorded chat of someone in :func:`people`."""
    return Recording.model_validate_json((FOLDER / f"{person_id}.json").read_text(encoding="utf-8"))


async def open_copy(person_id: str) -> UUID:
    """Copy a recorded chat to a new test user, and return their id."""
    person, chat = people()[person_id], recording(person_id)
    began = datetime.now(UTC) - timedelta(minutes=len(chat.turns))
    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        user_id: UUID = await conn.fetchval(
            "INSERT INTO users (display_name, is_test) VALUES ($1, TRUE) RETURNING user_id",
            f"Test person: {person.name}",
        )
        session_id = await conn.fetchval(
            "INSERT INTO sessions (user_id) VALUES ($1) RETURNING session_id", user_id
        )
        # The newest turn is found by time, so each needs its own.
        await conn.executemany(
            """
            INSERT INTO turns (session_id, user_id, turn_index, user_message, assistant_message,
                               intent_packet, flow_used, deployment_version, created_at)
            VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7, $8, $9)
            """,
            [
                (
                    session_id,
                    user_id,
                    i,
                    turn.student,
                    turn.mentor,
                    turn.packet,
                    FLOW,
                    f"recorded {chat.version}",
                    began + timedelta(minutes=i),
                )
                for i, turn in enumerate(chat.turns)
            ],
        )
    return user_id
