"""Elicitor: the ``elicit`` producer (SPEC_v2 §5.1).

One reflection that proves the coach heard this message, an optional
explicitly partial answer, and exactly one question aimed at the Directive's
dimension. No advice.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from career_coach.agents.producer import Draft, PrecheckedProducer
from career_coach.llm.factory import LLMFactory
from career_coach.models.cognition_io import ProducerInput
from career_coach.production.prechecks import PrecheckResult, run_prechecks

_MAX_RECENT_TURNS = 6


class ElicitorOutput(BaseModel):
    """The structured parts of an elicitation, assembled in code."""

    reflection: str = Field(..., min_length=1)
    partial_answer: str = ""
    question: str = Field(..., min_length=1)


class Elicitor(PrecheckedProducer):
    """Writes ``elicit`` replies."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``elicitor`` model config."""
        super().__init__("elicitor", factory)

    async def draft(
        self, data: ProducerInput, *, feedback: str | None, user_id: UUID | None
    ) -> Draft:
        """Render one elicitation, falling back to a templated question."""
        d = data.directive
        ctx = data.context
        carry = d.open_questions_to_carry[: max(1, d.voice_constraints.must_carry_questions)]
        fallback_text = self.render_prompt(
            "elicitor_fallback.j2",
            question=carry[0] if carry else None,
            dimension=d.scope.dimension_to_probe,
        ).strip()

        def fallback() -> ElicitorOutput:
            return ElicitorOutput(reflection="-", question="-")

        result = await self.run_structured(
            system_template="elicitor_system.j2",
            user_template="elicitor_user.j2",
            context={
                "turn_index": data.turn_index,
                "dimension": d.scope.dimension_to_probe,
                "carry": carry,
                "theory": ctx.session_theory.model_dump() if ctx.session_theory else None,
                "user_state": ctx.user_state.model_dump(mode="json") if ctx.user_state else None,
                "completeness": (
                    ctx.completeness.model_dump(mode="json") if ctx.completeness else None
                ),
                "corrections": ctx.recent_corrections or [],
                "recent_turns": data.recent_turns[-_MAX_RECENT_TURNS:],
                "user_message": data.user_message,
                "critic_feedback": feedback,
            },
            output_model=ElicitorOutput,
            fallback=fallback,
            user_id=user_id,
            log_input={"turn_index": data.turn_index, "dimension": d.scope.dimension_to_probe},
        )
        if result.fallback_reason is not None:
            text = fallback_text
        else:
            out = result.value
            parts = [out.reflection.strip(), out.partial_answer.strip(), out.question.strip()]
            text = "\n\n".join(p for p in parts if p)
        if d.voice_constraints.first_turn_framing:
            text = self.render_prompt("first_turn_framing.j2").strip() + "\n\n" + text
        return Draft(
            text,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            fallback_reason=result.fallback_reason,
        )

    def check(self, data: ProducerInput, text: str) -> PrecheckResult:
        """One question, no advice, no committee voice."""
        return run_prechecks(
            text,
            max_questions=1,
            ban_advice=data.directive.voice_constraints.ban_advice_verbs,
        )
