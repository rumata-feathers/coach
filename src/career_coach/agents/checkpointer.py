"""Checkpointer: the ``checkpoint`` producer (SPEC_v2 §5.6, §11).

Plays the user model back in plain words so the student can correct it. The
model fills four lists; the user-facing layout comes from
``checkpoint_render.j2``. If the model fails, the same layout is filled
straight from the user model.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field, ValidationInfo, field_validator

from career_coach.agents.producer import Draft, PrecheckedProducer
from career_coach.llm.factory import LLMFactory
from career_coach.models.cognition_io import ProducerInput
from career_coach.models.directive import ContextSlice
from career_coach.production.prechecks import PrecheckResult, run_prechecks

_MAX_RECENT_TURNS = 6
_CONFIDENT = 0.6


class CheckpointOutput(BaseModel):
    """The four parts of a checkpoint."""

    fairly_sure: list[str] = Field(default_factory=list)
    guessing: list[str] = Field(default_factory=list)
    confused_about: list[str] = Field(default_factory=list)
    what_this_is_about: str = ""

    @field_validator("fairly_sure", "guessing", "confused_about")
    @classmethod
    def _trim(cls, items: list[str], info: ValidationInfo) -> list[str]:
        """Drop blanks and cap each list (4 sure, 3 otherwise) instead of failing."""
        cap = 4 if info.field_name == "fairly_sure" else 3
        return [i.strip() for i in items if i.strip()][:cap]


def checkpoint_from_model(ctx: ContextSlice) -> CheckpointOutput:
    """Deterministic checkpoint built from the user model alone."""
    facts = ctx.facts or {}
    hyps = ctx.hypotheses or []
    return CheckpointOutput(
        fairly_sure=[f"{k.replace('_', ' ')}: {v}" for k, v in list(facts.items())[:4]]
        + [h.statement for h in hyps if h.confidence >= _CONFIDENT][: max(0, 4 - len(facts))],
        guessing=[h.statement for h in hyps if h.confidence < _CONFIDENT][:3],
        confused_about=[c.summary for c in (ctx.contradictions or [])][:3],
        what_this_is_about=(
            ctx.session_theory.what_seems_actually_at_stake if ctx.session_theory else ""
        ),
    )


class Checkpointer(PrecheckedProducer):
    """Writes ``checkpoint`` replies."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``checkpointer`` model config."""
        super().__init__("checkpointer", factory)

    async def draft(
        self, data: ProducerInput, *, feedback: str | None, user_id: UUID | None
    ) -> Draft:
        """Fill the checkpoint layout (from the model, or from the user model)."""
        ctx = data.context
        confused = data.directive.rule == "checkpoint_confusion"
        gaps = (
            [d for d, c in ctx.completeness.model_dump().items() if c["state"] == "not_probed"]
            if ctx.completeness
            else []
        )
        result = await self.run_structured(
            system_template="checkpointer_system.j2",
            user_template="checkpointer_user.j2",
            context={
                "turn_index": data.turn_index,
                "confused": confused,
                "facts": ctx.facts or {},
                "hypotheses": ctx.hypotheses or [],
                "contradictions": ctx.contradictions or [],
                "gaps": gaps,
                "user_state": ctx.user_state.model_dump(mode="json") if ctx.user_state else None,
                "theory": ctx.session_theory.model_dump() if ctx.session_theory else None,
                "recent_turns": data.recent_turns[-_MAX_RECENT_TURNS:],
                "user_message": data.user_message,
                "critic_feedback": feedback,
            },
            output_model=CheckpointOutput,
            fallback=lambda: checkpoint_from_model(ctx),
            user_id=user_id,
            log_input={"turn_index": data.turn_index, "confused": confused},
        )
        text = self.render_prompt(
            "checkpoint_render.j2", confused=confused, **result.value.model_dump()
        ).strip()
        return Draft(
            text,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            fallback_reason=result.fallback_reason,
        )

    def check(self, data: ProducerInput, text: str) -> PrecheckResult:
        """Only the closing question, no advice, no committee voice."""
        return run_prechecks(text, max_questions=1, ban_advice=True)
