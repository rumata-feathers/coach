"""The admin endpoint must be closed on a deployment without ADMIN_TOKEN."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from career_coach.api import routes

_REMOTE = "postgresql://u:p@db.example.com:5432/postgres"
_LOCAL = "postgresql://coach:coach@localhost:5432/coach"


def _settings(monkeypatch: pytest.MonkeyPatch, token: str | None, dsn: str) -> None:
    fake = SimpleNamespace(admin_token=token, supabase_db_url=dsn)
    monkeypatch.setattr(routes, "get_settings", lambda: fake)


@pytest.mark.parametrize(
    ("token", "dsn", "header"), [(None, _REMOTE, None), ("s3cret", _LOCAL, "wrong")]
)
async def test_refused(
    monkeypatch: pytest.MonkeyPatch, token: str | None, dsn: str, header: str | None
) -> None:
    _settings(monkeypatch, token, dsn)
    with pytest.raises(HTTPException):
        await routes._require_admin(header)


@pytest.mark.parametrize(
    ("token", "dsn", "header"), [(None, _LOCAL, None), ("s3cret", _REMOTE, "s3cret")]
)
async def test_allowed(
    monkeypatch: pytest.MonkeyPatch, token: str | None, dsn: str, header: str | None
) -> None:
    _settings(monkeypatch, token, dsn)
    await routes._require_admin(header)
