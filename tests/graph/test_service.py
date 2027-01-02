"""What the shared graph lets in, and that it never breaks a conversation."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from career_coach.graph import JobGraph, Offered
from career_coach.graph.models import KnownName
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient

_LIENS = Offered(name="Tax liens", kind="own", parent="Property investing", tags=["Buying assets"])


@pytest.fixture
def graph(llm: tuple[LLMFactory, MockLLMClient]) -> JobGraph:
    embeddings, repo = AsyncMock(), AsyncMock()
    embeddings.embed_many.side_effect = lambda names: [[0.0] for _ in names]
    repo.empty.return_value = False
    repo.known.return_value = {}
    repo.near.side_effect = lambda vectors, **_: [[] for _ in vectors]
    repo.missing.side_effect = lambda links: links
    return JobGraph(llm[0], embeddings=embeddings, repo=repo)


def _ruling(n: int, verdict: str, name: str = "", same_as: str = "") -> dict[str, object]:
    return {"n": n, "verdict": verdict, "name": name, "about": "a", "same_as": same_as}


async def _offer(
    graph: JobGraph, client: MockLLMClient, finds: list[Offered], answer: object
) -> tuple[dict[str, str], list[tuple[str, str]]]:
    client.queue(json.dumps(answer))
    await graph.offer(finds)
    ideas, links = graph._repo.save.await_args.args  # type: ignore[attr-defined]
    return {i.name: i.same_as for i in ideas}, [(x.source, x.target) for x in links]


async def test_only_what_passes_is_stored(
    llm: tuple[LLMFactory, MockLLMClient],
    graph: JobGraph,
) -> None:
    """Idea 3 is left out of the answer, so its link goes too, although it was approved."""
    answer = {"ideas": [_ruling(1, "new", "Tax liens"), _ruling(2, "new", "Property investing")]}
    ideas, links = await _offer(
        graph, llm[1], [_LIENS], answer | {"links": [{"n": n, "true": True} for n in (1, 2, 9)]}
    )
    assert ideas == {"Tax liens": "", "Property investing": ""}
    assert links == [("Property investing", "Tax liens")]


async def test_a_personal_name_is_cleaned_or_refused(
    llm: tuple[LLMFactory, MockLLMClient],
    graph: JobGraph,
) -> None:
    finds = [
        Offered(name="My uncle's garage", kind="own"),
        Offered(name="Our family bakery", kind="own"),
        Offered(name="Call 07700900123", kind="job"),
        Offered(name="Caring for dad", kind="job"),
    ]
    answer = {
        "ideas": [
            _ruling(1, "new", "Car repair garage"),
            _ruling(2, "new", "Our family bakery"),
            _ruling(3, "new"),
            _ruling(4, "new", "Caring for dad") | {"personal": True},
        ]
    }
    ideas, _ = await _offer(graph, llm[1], finds, answer)
    assert ideas == {"Car repair garage": ""}


async def test_one_idea_in_other_words_joins_the_stored_one(
    llm: tuple[LLMFactory, MockLLMClient],
    graph: JobGraph,
) -> None:
    close = [KnownName(node_id=uuid4(), name="Tax lien investing", kind="own")]
    graph._repo.near.side_effect = lambda vectors, **_: [close for _ in vectors]  # type: ignore[attr-defined]
    answer = {
        "ideas": [
            _ruling(1, "same", "Tax liens", "tax lien investing"),
            _ruling(2, "same", "Property investing", "Something it was never shown"),
        ]
    }
    ideas, _ = await _offer(graph, llm[1], [_LIENS], answer)
    assert ideas == {"Tax liens": "Tax lien investing"}


async def test_a_field_never_merges_into_a_job(
    llm: tuple[LLMFactory, MockLLMClient], graph: JobGraph
) -> None:
    close = [KnownName(node_id=uuid4(), name="Property investor", kind="job")]
    graph._repo.near.side_effect = lambda vectors, **_: [close for _ in vectors]  # type: ignore[attr-defined]
    finds = [Offered(name="Property investing", kind="area"), Offered(name="Lettings", kind="own")]
    answer = {
        "ideas": [
            _ruling(1, "same", "Property investing", "Property investor"),
            _ruling(2, "same", "Lettings", "Property investing"),
        ]
    }
    ideas, _ = await _offer(graph, llm[1], finds, answer)
    assert ideas == {"Property investing": "", "Lettings": ""}


async def test_known_finds_cost_no_model_call(
    llm: tuple[LLMFactory, MockLLMClient],
    graph: JobGraph,
) -> None:
    graph._repo.known.return_value = {  # type: ignore[attr-defined]
        key: KnownName(node_id=uuid4(), name=key, kind="own")
        for key in ("tax-liens", "property-investing", "buying-assets")
    }
    graph._repo.missing.side_effect = lambda links: []  # type: ignore[attr-defined]
    await graph.offer([_LIENS])
    assert not llm[1].calls


async def test_failures_never_reach_the_caller(
    llm: tuple[LLMFactory, MockLLMClient],
    graph: JobGraph,
) -> None:
    llm[1].queue("not json", "still not json")
    await graph.offer([_LIENS])
    assert graph._repo.save.await_args.args == ([], [])  # type: ignore[attr-defined]
    graph._embeddings.embed_many.side_effect = RuntimeError("down")  # type: ignore[attr-defined]
    await graph.offer([_LIENS])
    graph._repo.known.side_effect = RuntimeError("down")  # type: ignore[attr-defined]
    await graph.offer([_LIENS])
    assert await graph.related(["Buying assets"]) == []
