"""Saved searches stand in for real ones in test conversations."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import AsyncMock

from career_coach.web.client import SearchResult
from career_coach.web.saved import SavedSearchClient

_PAGE = SearchResult(url="https://a.uk", title="Pay", snippet="Band 5")


async def test_a_real_search_is_saved_once_and_found_again(tmp_path: Path) -> None:
    path = tmp_path / "saved.jsonl"
    live = AsyncMock()
    live.search.return_value = [_PAGE]
    recording = SavedSearchClient(path, live=live)
    for _ in range(2):
        assert await recording.search("paramedic salary NHS 2026") == [_PAGE]
    live.search.assert_awaited_once()

    saved = SavedSearchClient(path)
    assert await saved.search("NHS paramedic salary 2027") == [_PAGE]
    assert await saved.search("tattoo apprenticeship Cardiff") == []
    assert await saved.fetch("https://a.uk") == "Band 5"


async def test_an_empty_library_finds_nothing(tmp_path: Path) -> None:
    assert await SavedSearchClient(tmp_path / "none.jsonl").search("anything") == []
