"""Second reader: catches idle questions and job ideas that come too soon.

The mentor judges its own questions and lets itself off lightly, so a small model
that did not write the reply reads it. Fails open: a broken reader never costs the
person a reply.
"""

from __future__ import annotations

import logging
from uuid import UUID

from career_coach.agents.base import Agent
from career_coach.llm.factory import LLMFactory
from career_coach.models.mentor import ReaderInput, ReaderVerdict

logger = logging.getLogger("career_coach.agents.reader")


class Reader(Agent):
    """Reads one mentor reply before it is sent."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``reader`` model config."""
        super().__init__("reader", factory)

    async def run(self, data: ReaderInput, *, user_id: UUID | None = None) -> ReaderVerdict:
        """Judge ``data.reply``; no fault found when the model cannot answer."""
        try:
            result = await self.run_structured(
                system_template="reader_system.j2",
                user_template="reader_user.j2",
                context=data.model_dump(),
                output_model=ReaderVerdict,
                fallback=ReaderVerdict,
                user_id=user_id,
                log_input={"reply_len": len(data.reply)},
            )
        except Exception:
            logger.warning("Reader failed; sending the reply as it is.", exc_info=True)
            return ReaderVerdict()
        verdict = result.value
        if "?" not in data.reply:
            verdict = verdict.model_copy(update={"asks_about": "none"})
        return verdict

    def feedback(self, verdict: ReaderVerdict, missing: list[str]) -> str:
        """What to tell the mentor about a refused reply."""
        return self.render_prompt("reader_feedback.j2", verdict=verdict, missing=missing).strip()
