"""Dead pages are not offered as sources."""

from __future__ import annotations

import httpx

from career_coach.web.links import gone


async def test_only_missing_pages_are_gone() -> None:
    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/slow":
            raise httpx.ReadTimeout("slow")
        if request.url.path == "/taken-down":
            return httpx.Response(200, text="<title>\nPage not found - Jobs</title>")
        return httpx.Response({"/old": 404, "/robots": 403}.get(request.url.path, 200))

    urls = [f"https://jobs.example/{p}" for p in ("old", "taken-down", "robots", "slow", "live")]
    assert await gone(urls, transport=httpx.MockTransport(answer)) == set(urls[:2])
