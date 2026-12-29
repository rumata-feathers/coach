"""TurnPipeline.drain_background: wait for fire-and-forget work (serverless hosts)."""

from __future__ import annotations

import asyncio
from pathlib import Path

from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient
from career_coach.pipeline.turn import TurnPipeline

_CONFIG = Path(__file__).resolve().parents[2] / "config" / "models.yaml"


def _pipeline() -> TurnPipeline:
    factory = LLMFactory(config_path=_CONFIG)
    factory.register_client("huggingface", MockLLMClient())
    return TurnPipeline(factory)


async def test_drain_waits_for_spawned_work() -> None:
    pipeline = _pipeline()
    done: list[str] = []

    async def work() -> None:
        await asyncio.sleep(0.02)
        done.append("profiler")

    pipeline._spawn(work(), name="profiler-test")
    await pipeline.drain_background(timeout_s=1.0)
    assert done == ["profiler"]


async def test_drain_with_nothing_pending_returns() -> None:
    await _pipeline().drain_background(timeout_s=0.01)


async def test_drain_gives_up_after_timeout() -> None:
    pipeline = _pipeline()
    release = asyncio.Event()

    async def stuck() -> None:
        await release.wait()

    pipeline._spawn(stuck(), name="stuck")
    await pipeline.drain_background(timeout_s=0.01)
    release.set()
    await asyncio.sleep(0)
