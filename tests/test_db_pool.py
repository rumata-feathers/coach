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


def _connector(monkeypatch: pytest.MonkeyPatch, failures: list[Exception]) -> list[Any]:
    calls: list[Any] = []

    async def connect(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        if failures:
            raise failures.pop(0)
        return "connection"

    monkeypatch.setattr(db, "_CONNECT_RETRY_DELAYS_S", (0.0, 0.0))
    monkeypatch.setattr(asyncpg, "connect", connect)
    return calls


async def test_waits_for_a_free_connection(monkeypatch: pytest.MonkeyPatch) -> None:
    full = asyncpg.InternalServerError("(EMAXCONN) max client connections reached, limit: 200")
    calls = _connector(monkeypatch, [full, asyncpg.TooManyConnectionsError("full")])
    assert await db._connect("dsn") == "connection"
    assert len(calls) == 3


async def test_gives_up_when_it_stays_full(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _connector(monkeypatch, [asyncpg.TooManyConnectionsError("full") for _ in range(9)])
    with pytest.raises(asyncpg.TooManyConnectionsError):
        await db._connect("dsn")
    assert len(calls) == 3


async def test_other_errors_fail_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _connector(monkeypatch, [asyncpg.InvalidPasswordError("no")])
    with pytest.raises(asyncpg.InvalidPasswordError):
        await db._connect("dsn")
    assert len(calls) == 1


async def test_opening_the_pool_does_not_connect(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _connector(monkeypatch, [])
    monkeypatch.setattr(db, "_pool", None)
    pool = await db.get_pool()
    assert calls == []
    pool.terminate()
