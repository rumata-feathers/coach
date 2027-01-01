"""Search results saved on disk, so test conversations do not spend real searches.

Simulated students word things differently every run, so an exact match is rare. The
saved query sharing most words is used instead when it is close enough; otherwise the
search finds nothing, which the coach must cope with anyway.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from uuid import UUID

from career_coach.web.client import SearchResult, WebSearchClient

_CLOSE = 0.5
_COMMON = {"a", "an", "the", "in", "of", "for", "to", "and", "how", "what", "is", "do", "uk"}


class SavedSearchClient:
    """Answers from a file of earlier searches, one JSON object per line."""

    def __init__(self, path: Path, *, live: WebSearchClient | None = None) -> None:
        """Load ``path``. With ``live``, unknown queries are searched for real and saved."""
        self._path = path
        self._live = live
        self._saved: dict[str, list[SearchResult]] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                entry = json.loads(line)
                results = [SearchResult.model_validate(r) for r in entry["results"]]
                self._saved[entry["query"]] = results

    async def search(
        self,
        query: str,
        *,
        max_results: int = 5,
        recency_days: int | None = None,
        turn_id: UUID | None = None,
    ) -> list[SearchResult]:
        """The results of the closest saved query, or a real search when allowed."""
        if self._live is None:
            return self._closest(query)[:max_results]
        if query not in self._saved:
            found = await self._live.search(
                query, max_results=max_results, recency_days=recency_days, turn_id=turn_id
            )
            self._saved[query] = found
            if found:
                self._append(query, found)
        return self._saved[query][:max_results]

    async def fetch(self, url: str) -> str:
        """The saved text of ``url``, or the real page when allowed."""
        if self._live is not None:
            return await self._live.fetch(url)
        for results in self._saved.values():
            for result in results:
                if result.url == url:
                    return result.content or result.snippet
        return ""

    def _append(self, query: str, results: list[SearchResult]) -> None:
        self._path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"query": query, "results": [r.model_dump(mode="json") for r in results]}
        with self._path.open("a") as file:
            file.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _closest(self, query: str) -> list[SearchResult]:
        asked = _words(query)
        score, best = max(
            ((_overlap(asked, _words(saved)), saved) for saved in self._saved),
            default=(0.0, ""),
        )
        return self._saved[best] if score >= _CLOSE else []


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z]+", text.lower()) if w not in _COMMON}


def _overlap(one: set[str], other: set[str]) -> float:
    return len(one & other) / len(one | other) if one | other else 0.0
