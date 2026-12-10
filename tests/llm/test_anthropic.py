"""Unit tests for :class:`AnthropicClient` against a stubbed SDK client."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from anthropic.types import TextBlock

from career_coach.llm.anthropic import AnthropicClient
from career_coach.llm.client import Message


class _StubMessages:
    """Records ``create`` kwargs and returns a canned response."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    async def create(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        return SimpleNamespace(
            content=[TextBlock(type="text", text='{"ok": true}')],
            usage=SimpleNamespace(input_tokens=11, output_tokens=7),
        )


def _client() -> tuple[AnthropicClient, _StubMessages]:
    stub = _StubMessages()
    sdk = SimpleNamespace(messages=stub)
    return AnthropicClient(client=sdk), stub  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_temperature_is_not_sent() -> None:
    """Current Claude models reject sampling params, so we never send them."""
    client, stub = _client()
    await client.complete([Message(role="user", content="hi")], "claude-haiku-5-5", temperature=0.2)
    assert "temperature" not in stub.kwargs


@pytest.mark.asyncio
async def test_effort_maps_to_output_config() -> None:
    client, stub = _client()
    await client.complete(
        [Message(role="user", content="hi")],
        "claude-haiku-5-5",
        extra_body={"effort": "low", "chat_template_kwargs": {"enable_thinking": False}},
    )
    assert stub.kwargs["output_config"] == {"effort": "low"}
    assert "chat_template_kwargs" not in stub.kwargs


@pytest.mark.asyncio
async def test_system_split_and_usage() -> None:
    client, stub = _client()
    resp = await client.complete(
        [
            Message(role="system", content="be brief"),
            Message(role="user", content="hi"),
            Message(role="assistant", content="hello"),
            Message(role="user", content="json please"),
        ],
        "claude-sonnet-5-5",
        response_format="json",
    )
    assert stub.kwargs["system"].startswith("be brief")
    assert [m["role"] for m in stub.kwargs["messages"]] == ["user", "assistant", "user"]
    assert "output_config" not in stub.kwargs
    assert resp.text == '{"ok": true}'
    assert (resp.tokens_in, resp.tokens_out) == (11, 7)
