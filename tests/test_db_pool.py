"""How the site connects to a shared database: address, and waiting for a slot."""

from __future__ import annotations

from typing import Any

import asyncpg
import pytest

from career_coach import db


@pytest.mark.parametrize(
    ("dsn", "expected"),
    [
        (
            "postgresql://u.ref:p%40w@aws-1-x.pooler.supabase.com:5432/postgres?a=b",
            "postgresql://u.ref:p%40w@aws-1-x.pooler.supabase.com:6543/postgres?a=b",
        ),
        (
            "postgresql://u:p@aws-1-x.pooler.supabase.com/postgres",
            "postgresql://u:p@aws-1-x.pooler.supabase.com:6543/postgres",
        ),
        *[
            (same, same)
            for same in (
                "postgresql://u:p@aws-1-x.pooler.supabase.com:6543/postgres",
                "postgresql://u:p@db.ref.supabase.co:5432/postgres",
                "postgresql://coach:coach@localhost:5432/coach",
            )
        ],
    ],
)
def test_shared_dsn(dsn: str, expected: str) -> None:
    assert db.shared_dsn(dsn) == expected


@pytest.fixture
def no_waiting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "_pool", None)
    monkeypatch.setattr(db, "_OPEN_RETRY_DELAYS_S", (0.0, 0.0))


def _opener(monkeypatch: pytest.MonkeyPatch, failures: list[Exception]) -> list[str]:
    calls: list[str] = []

    async def open_pool(dsn: str) -> Any:
        calls.append(dsn)
        if failures:
            raise failures.pop(0)
        return "pool"

    monkeypatch.setattr(db, "_open_pool", open_pool)
    return calls


async def test_waits_for_a_free_connection(
    no_waiting: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    full = asyncpg.InternalServerError("(EMAXCONNSESSION) max clients reached in session mode")
    calls = _opener(monkeypatch, [full, asyncpg.TooManyConnectionsError("full")])
    assert await db.get_pool() == "pool"
    assert len(calls) == 3


async def test_gives_up_when_it_stays_full(
    no_waiting: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _opener(monkeypatch, [asyncpg.TooManyConnectionsError("full") for _ in range(9)])
    with pytest.raises(asyncpg.TooManyConnectionsError):
        await db.get_pool()
    assert len(calls) == 3


async def test_other_errors_fail_at_once(no_waiting: None, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _opener(monkeypatch, [asyncpg.InvalidPasswordError("no")])
    with pytest.raises(asyncpg.InvalidPasswordError):
        await db.get_pool()
    assert len(calls) == 1
