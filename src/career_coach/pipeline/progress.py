"""Live progress events for one turn (SPEC_v2: the SSE indicator is mission-critical).

The pipeline reports each step through a context variable, so nodes need no
extra arguments and a turn without a listener costs nothing. ``/chat`` turns
the events into ``event: progress`` SSE messages.

Labels are what the student sees while waiting. They never name internal
agents (the committee-voice rule applies to the UI too).
"""

from __future__ import annotations

import functools
import logging
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from typing import Any, ParamSpec, TypeVar

from pydantic import BaseModel

logger = logging.getLogger("career_coach.pipeline.progress")

P = ParamSpec("P")
R = TypeVar("R")

STEP_LABELS: dict[str, str] = {
    "understander": "Reading your message",
    "cognition": "Thinking about what you said",
    "navigator": "Deciding how to respond",
    "orchestrator": "Deciding how to respond",
    "onboarding": "Writing a reply",
    "explore": "Finding your place on the map",
    "explorer": "Mapping the options",
    "elicitor": "Finding the right question",
    "checkpointer": "Putting together how I see you",
    "map": "Writing a reply",
    "coach": "Writing a reply",
    "coach_escalation": "Writing a reply",
    "researcher": "Looking things up",
    "devils_advocate": "Checking the other side",
    "synthesizer": "Bringing it together",
    "critic": "Checking the reply",
    "supervisor": "Final check",
}


class ProgressEvent(BaseModel):
    """One step of a turn, as sent to the client."""

    step: str
    label: str
    detail: dict[str, Any] | None = None


ProgressSink = Callable[[ProgressEvent], None]

_sink: ContextVar[ProgressSink | None] = ContextVar("progress_sink", default=None)


def set_sink(sink: ProgressSink | None) -> Any:
    """Install ``sink`` for the current context; returns a reset token."""
    return _sink.set(sink)


def reset_sink(token: Any) -> None:
    """Undo :func:`set_sink`."""
    _sink.reset(token)


def emit(step: str, detail: dict[str, Any] | None = None) -> None:
    """Report ``step`` to the current listener, if any. Never raises."""
    sink = _sink.get()
    if sink is None:
        return
    try:
        sink(ProgressEvent(step=step, label=STEP_LABELS.get(step, "Working"), detail=detail))
    except Exception:
        logger.exception("Progress sink failed for step %s", step)


def tracked(step: str, fn: Callable[P, Awaitable[R]]) -> Callable[P, Awaitable[R]]:
    """Wrap a graph node so it emits ``step`` when it starts."""

    @functools.wraps(fn)
    async def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
        emit(step)
        return await fn(*args, **kwargs)

    return wrapper
