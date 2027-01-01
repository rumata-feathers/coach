"""Shared by the atlas tests."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

import career_coach.agents.base as base
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient

_ROOT = Path(__file__).parents[2]


@pytest.fixture
def llm(monkeypatch: pytest.MonkeyPatch) -> tuple[LLMFactory, MockLLMClient]:
    """A factory whose agents all share one scripted client, without a database."""

    async def no_log(**_: Any) -> None:
        return None

    monkeypatch.setattr(base, "log_agent_call", no_log)
    factory = LLMFactory(_ROOT / "config" / "models.yaml")
    client = MockLLMClient()
    monkeypatch.setattr(factory, "client_for", lambda name: client)
    return factory, client
