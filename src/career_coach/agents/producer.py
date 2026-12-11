"""Shared draft → pre-check → one-retry loop for v2 producers (SPEC_v2 §5, §6)."""

from __future__ import annotations

import logging
from abc import abstractmethod
from uuid import UUID

from career_coach.agents.base import Agent
from career_coach.models.cognition_io import ProducerInput, ProducerOutput
from career_coach.production.prechecks import PrecheckResult

logger = logging.getLogger("career_coach.agents.producer")


class Draft:
    """One rendered attempt."""

    __slots__ = ("fallback_reason", "text", "tokens_in", "tokens_out")

    def __init__(
        self, text: str, *, tokens_in: int, tokens_out: int, fallback_reason: str | None
    ) -> None:
        """Hold the rendered text and its cost."""
        self.text = text
        self.tokens_in = tokens_in
        self.tokens_out = tokens_out
        self.fallback_reason = fallback_reason


class PrecheckedProducer(Agent):
    """A producer whose drafts must pass deterministic pre-checks.

    Subclasses implement :meth:`draft` and :meth:`check`. :meth:`run` drafts,
    checks, and on failure drafts once more with the check feedback. A second
    failure is returned as is, with the failures recorded, so the Supervisor
    and the logs can see it.
    """

    @abstractmethod
    async def draft(
        self, data: ProducerInput, *, feedback: str | None, user_id: UUID | None
    ) -> Draft:
        """Produce one attempt, using ``feedback`` from a failed check if given."""

    @abstractmethod
    def check(self, data: ProducerInput, text: str) -> PrecheckResult:
        """Run this producer's deterministic pre-checks on ``text``."""

    async def run(self, data: ProducerInput, *, user_id: UUID | None = None) -> ProducerOutput:
        """Draft, check, and retry once on a failed check."""
        first = await self.draft(data, feedback=data.critic_feedback, user_id=user_id)
        result = self.check(data, first.text)
        if result.passed:
            return self._output(first, result, retries=0)
        logger.info("%s pre-check failed (%s); retrying once.", self.name, result.failures)
        second = await self.draft(data, feedback=result.feedback, user_id=user_id)
        second.tokens_in += first.tokens_in
        second.tokens_out += first.tokens_out
        return self._output(second, self.check(data, second.text), retries=1)

    @staticmethod
    def _output(draft: Draft, result: PrecheckResult, *, retries: int) -> ProducerOutput:
        return ProducerOutput(
            response_text=draft.text,
            precheck_failures=list(result.failures),
            retry_count=retries,
            fallback_reason=draft.fallback_reason,
            tokens_in=draft.tokens_in,
            tokens_out=draft.tokens_out,
        )
