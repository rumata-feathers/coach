"""Which page each address opens."""

from __future__ import annotations

import pytest
from httpx import ASGITransport, AsyncClient

from career_coach.api.main import app


@pytest.mark.parametrize(
    ("path", "title"),
    [
        ("/", "Your career map"),
        ("/?utm_source=x", "Your career map"),
        ("/map/", "Your career map"),
        ("/map", "Your career map"),
        ("/?mentor", "Career Coach"),
        ("/v2", "Career Coach"),
        ("/try/", "Test people"),
        ("/compare/", "Which is better?"),
    ],
)
async def test_every_address_opens_its_page(path: str, title: str) -> None:
    transport = ASGITransport(app=app)
    async with AsyncClient(
        transport=transport, base_url="http://test", follow_redirects=True
    ) as client:
        page = await client.get(path)
    assert page.status_code == 200
    assert f"<title>{title}</title>" in page.text
