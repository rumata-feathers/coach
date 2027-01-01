"""Drop search results whose page no longer exists, so every source can be opened."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Sequence

import httpx

_GONE = {404, 410}
_TIMEOUT_S = 3.0
_HEAD_BYTES = 20_000
_MISSING_TITLE = re.compile(
    r"<title[^>]*>[^<]*(?:not found|no longer (?:available|exists)|\b404\b)", re.IGNORECASE
)
_HEADERS = {"User-Agent": "Mozilla/5.0 (compatible; link-check)"}


async def gone(
    urls: Sequence[str], *, transport: httpx.AsyncBaseTransport | None = None
) -> set[str]:
    """The ``urls`` that answer "not found".

    A slow page, or one that refuses robots, may still open for a person, so only
    a clear 404 or 410 counts, or a title that says so: the UK apprenticeship
    site answers 200 for adverts it has taken down.
    """
    async with httpx.AsyncClient(
        timeout=_TIMEOUT_S, follow_redirects=True, headers=_HEADERS, transport=transport
    ) as client:

        async def dead(url: str) -> bool:
            try:
                async with client.stream("GET", url) as response:
                    if response.status_code in _GONE:
                        return True
                    head = b""
                    async for chunk in response.aiter_bytes():
                        head += chunk
                        if len(head) >= _HEAD_BYTES or b"</title>" in head:
                            break
                    return bool(_MISSING_TITLE.search(head.decode("utf-8", "ignore")))
            except (httpx.HTTPError, httpx.InvalidURL):
                return False

        flags = await asyncio.gather(*(dead(u) for u in urls))
    return {url for url, flag in zip(urls, flags, strict=True) if flag}
