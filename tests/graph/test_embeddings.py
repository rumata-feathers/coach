"""The batch call to the embedding endpoint."""

from __future__ import annotations

import json

import httpx
import pytest

from career_coach.memory.embeddings import EmbeddingsClient


async def test_one_vector_per_text_in_order() -> None:
    def reply(request: httpx.Request) -> httpx.Response:
        assert request.url.host == "router.huggingface.co"
        return httpx.Response(
            200, json=[[float(len(t)), 0.5] for t in json.loads(request.content)["inputs"]]
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as http:
        client = EmbeddingsClient(api_token="t", http_client=http)
        assert await client.embed_many(["a", "bcd"]) == [[1.0, 0.5], [3.0, 0.5]]
        with pytest.raises(ValueError, match="one vector"):
            await EmbeddingsClient(
                api_token="t",
                http_client=httpx.AsyncClient(
                    transport=httpx.MockTransport(lambda _: httpx.Response(200, json=[[1.0]]))
                ),
            ).embed_many(["a", "b"])
