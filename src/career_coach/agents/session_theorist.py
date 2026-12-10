"""Session Theorist (SPEC_v2 §4.2): what is this conversation really about?

Cognition agent. Emits a :class:`SessionTheory` and never user-facing text.
"""

from __future__ import annotations

from uuid import UUID

from career_coach.agents.base import Agent, StructuredResult
from career_coach.llm.factory import LLMFactory
from career_coach.models.cognition import SessionTheory
from career_coach.models.cognition_io import SessionTheoristInput

_MAX_RECENT_TURNS = 10


class SessionTheorist(Agent):
    """Maintains a typed theory of the current session."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``session_theorist`` model config."""
        super().__init__("session_theorist", factory)

    async def run(
        self,
        data: SessionTheoristInput,
        *,
        turn_id: UUID | None = None,
        user_id: UUID | None = None,
    ) -> StructuredResult[SessionTheory]:
        """Update the session theory for this turn.

        On a parse failure the prior theory is kept unchanged (or a blank,
        low-confidence theory on the first turn), and ``fallback_reason`` is
        set so the Navigator does not read a failed call as confusion.
        """
        prior = data.prior_theory
        ctx = data.context

        def fallback() -> SessionTheory:
            base = prior or SessionTheory()
            return base.model_copy(update={"last_updated_turn": data.turn_index})

        result = await self.run_structured(
            system_template="session_theorist_system.j2",
            user_template="session_theorist_user.j2",
            context={
                "turn_index": data.turn_index,
                "prior_theory": prior.model_dump(mode="json") if prior else None,
                "facts": ctx.facts or {},
                "corrections": ctx.recent_corrections or [],
                "contradictions": ctx.contradictions or [],
                "recent_turns": data.recent_turns[-_MAX_RECENT_TURNS:],
                "intent": data.intent,
                "user_message": data.user_message,
            },
            output_model=SessionTheory,
            fallback=fallback,
            turn_id=turn_id,
            user_id=user_id,
            log_input={
                "turn_index": data.turn_index,
                "has_prior_theory": prior is not None,
                "num_recent_turns": len(data.recent_turns),
            },
        )
        result.value = result.value.model_copy(update={"last_updated_turn": data.turn_index})
        return result
