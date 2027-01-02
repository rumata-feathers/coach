"""Notes from a CV: contact details never survive, and a useless file gives none."""

from __future__ import annotations

import json

from career_coach.agents.added_reader import AddedReader
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient


async def test_contact_details_are_removed(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    notes = [
        "Ran the till, call +44 7700 900123 or a@b.com",
        "See www.linkedin.com/in/x",
        "BSc 2024 - 2027, 2:1",
    ]
    labels = ["Ran a till", "", "Economics"]
    pairs = [{"note": n, "label": k} for n, k in zip(notes, labels, strict=True)]
    mock_llm.queue(json.dumps({"kind": "cv", "notes": pairs}))
    added = await AddedReader(factory).run("text")
    assert added is not None
    assert added.notes == ["Ran the till, call or", "See", "BSc 2024 - 2027, 2:1"]
    assert added.labels == ["Ran a till", "Economics"]
    assert AddedReader(factory).message(added) == "I've added my CV."


async def test_a_useless_file_gives_no_notes(mock_llm: MockLLMClient, factory: LLMFactory) -> None:
    mock_llm.queue(json.dumps({"kind": "unusable", "notes": ["a recipe"]}))
    added = await AddedReader(factory).run("text")
    assert added is not None and added.notes == []


async def test_a_failed_reading_is_not_an_empty_file(
    mock_llm: MockLLMClient, factory: LLMFactory
) -> None:
    mock_llm.queue("nope", "nope")
    assert await AddedReader(factory).run("text") is None
