"""SSE framing for /chat: progress events, keepalives, final payload (Task A7)."""

from __future__ import annotations

import asyncio
import json
from uuid import uuid4

from career_coach.api.routes import turn_event_stream
from career_coach.pipeline.progress import ProgressEvent, ProgressSink
from career_coach.pipeline.turn import TurnResult

_SESSION = uuid4()


async def _collect(run: object, keepalive_s: float = 5.0) -> list[str]:
    return [m async for m in turn_event_stream(run, user_id=uuid4(), keepalive_s=keepalive_s)]  # type: ignore[arg-type]


async def test_progress_then_result() -> None:
    async def run(sink: ProgressSink) -> TurnResult:
        sink(ProgressEvent(step="understander", label="Reading your message"))
        await asyncio.sleep(0)
        sink(ProgressEvent(step="elicitor", label="Finding the right question"))
        return TurnResult(response="What drew you there?", turn_id=None, session_id=_SESSION)

    msgs = await _collect(run)

    progress = [m for m in msgs if m.startswith("event: progress")]
    assert [json.loads(m.split("data: ", 1)[1])["step"] for m in progress] == [
        "understander",
        "elicitor",
    ]
    final = msgs[-1]
    assert final.startswith("data: ")
    assert json.loads(final[6:])["response"] == "What drew you there?"


async def test_keepalive_while_waiting() -> None:
    async def run(sink: ProgressSink) -> TurnResult:
        await asyncio.sleep(0.05)
        return TurnResult(response="ok", turn_id=None, session_id=_SESSION)

    msgs = await _collect(run, keepalive_s=0.01)
    assert ": keepalive\n\n" in msgs
    assert msgs[-1].startswith("data: ")


async def test_error_is_a_data_payload() -> None:
    async def run(sink: ProgressSink) -> TurnResult:
        raise RuntimeError("boom")

    msgs = await _collect(run)
    assert json.loads(msgs[-1][6:]) == {"error": "pipeline_error", "message": "boom"}


async def test_after_runs_once_result_is_sent() -> None:
    order: list[str] = []

    async def run(sink: ProgressSink) -> TurnResult:
        return TurnResult(response="ok", turn_id=None, session_id=_SESSION)

    async def after() -> None:
        order.append("after")

    stream = turn_event_stream(run, user_id=uuid4(), after=after)
    async for msg in stream:
        if msg.startswith("data: "):
            order.append("result")
    assert order == ["result", "after"]


async def test_after_failure_does_not_break_stream() -> None:
    async def run(sink: ProgressSink) -> TurnResult:
        return TurnResult(response="ok", turn_id=None, session_id=_SESSION)

    async def after() -> None:
        raise RuntimeError("profiler down")

    msgs = [m async for m in turn_event_stream(run, user_id=uuid4(), after=after)]
    assert json.loads(msgs[-1][6:])["response"] == "ok"
