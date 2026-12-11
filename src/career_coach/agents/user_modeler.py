"""User Modeler (SPEC_v2 §4.3, amended by docs/v2_review.md §3).

Per turn, on the critical path, it updates the completeness vector, the
theory-of-mind :class:`UserState`, open questions, contradictions and
corrections. New contradictions become re-examination cards right away: the
modeler already runs every turn, so the separate Profiler ContradictionSignal
round-trip of SPEC_v2 §9.2 is not needed.

The periodic audit (:class:`UserModelerAudit`) runs off the critical path at
session start and every ``AUDIT_EVERY_TURNS`` turns.
"""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, Field

from career_coach.agents.base import Agent, StructuredResult
from career_coach.llm.factory import LLMFactory
from career_coach.models.cognition import (
    DIMENSION_PRIORITY,
    AuditFinding,
    CompletenessVector,
    Contradiction,
    Correction,
    Coverage,
    Dimension,
    OpenQuestion,
    UserState,
    UserView,
)
from career_coach.models.cognition_io import UserModelerInput

AUDIT_EVERY_TURNS = 10
_MAX_RECENT_TURNS = 8
_MAX_CORRECTIONS = 5
_MAX_MODELER_QUESTIONS = 3
# The replay gate saw cards on 25% of turns; one new card per turn at most.
_MAX_NEW_CONTRADICTIONS = 1
_RANK = {"not_probed": 0, "partial": 1, "sufficient": 2}


class _QuestionDraft(BaseModel):
    question: str = Field(..., min_length=1)
    dimension: Dimension | None = None
    priority: int = Field(default=5, ge=1, le=10)


class UserModelerOutput(BaseModel):
    """What the per-turn LLM call returns (merged into a :class:`UserView`)."""

    completeness: CompletenessVector
    user_state: UserState = Field(default_factory=UserState)
    open_questions: list[_QuestionDraft] = Field(default_factory=list)
    new_contradictions: list[Contradiction] = Field(default_factory=list)
    corrections: list[Correction] = Field(default_factory=list)


class AuditOutput(BaseModel):
    """What the periodic audit returns."""

    findings: list[AuditFinding] = Field(default_factory=list)


def merge_completeness(
    prior: CompletenessVector, new: CompletenessVector, turn_index: int
) -> CompletenessVector:
    """Merge a fresh completeness read into the prior one.

    Coverage never silently regresses: a dimension can drop from ``partial``
    or ``sufficient`` only to ``contradictory``, which is itself a signal.
    ``last_evidence_turn`` moves to this turn whenever the state changes.
    """
    merged: dict[str, Coverage] = {}
    for dim in DIMENSION_PRIORITY:
        old = prior.get(dim)
        cur = new.get(dim)
        regress = (
            cur.state != "contradictory"
            and old.state in _RANK
            and cur.state in _RANK
            and _RANK[cur.state] < _RANK[old.state]
        )
        if regress:
            merged[dim] = old
        elif cur.state != old.state:
            merged[dim] = cur.model_copy(update={"last_evidence_turn": turn_index})
        else:
            merged[dim] = cur.model_copy(
                update={
                    "last_evidence_turn": old.last_evidence_turn,
                    "notes": cur.notes or old.notes,
                }
            )
    return CompletenessVector.model_validate({k: v.model_dump() for k, v in merged.items()})


def merge_view(prior: UserView, out: UserModelerOutput, turn_index: int) -> UserView:
    """Fold one turn's :class:`UserModelerOutput` into ``prior``."""
    kept_questions = [q for q in prior.open_questions_queue if q.source != "modeler"]
    fresh = [
        OpenQuestion(question=q.question, dimension=q.dimension, priority=q.priority)
        for q in out.open_questions[:_MAX_MODELER_QUESTIONS]
    ]
    known = {c.summary.strip().lower() for c in prior.contradictions}
    fresh_contradictions = [
        c for c in out.new_contradictions if c.summary.strip().lower() not in known
    ][:_MAX_NEW_CONTRADICTIONS]
    contradictions = list(prior.contradictions) + fresh_contradictions
    corrections = (list(prior.recent_corrections) + list(out.corrections))[-_MAX_CORRECTIONS:]
    return prior.model_copy(
        update={
            "completeness": merge_completeness(prior.completeness, out.completeness, turn_index),
            "user_state": out.user_state,
            "open_questions_queue": kept_questions + fresh,
            "contradictions": contradictions,
            "recent_corrections": corrections,
        }
    )


class UserModeler(Agent):
    """Per-turn user-model update."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``user_modeler`` model config."""
        super().__init__("user_modeler", factory)

    async def run(
        self,
        data: UserModelerInput,
        *,
        turn_id: UUID | None = None,
        user_id: UUID | None = None,
    ) -> tuple[StructuredResult[UserModelerOutput], UserView, list[Contradiction]]:
        """Update the user view for this turn.

        Returns:
            ``(raw result, merged UserView, newly detected contradictions)``.
            On failure the prior view is returned unchanged.
        """
        prior = data.prior_view

        def fallback() -> UserModelerOutput:
            return UserModelerOutput(completeness=prior.completeness, user_state=prior.user_state)

        result = await self.run_structured(
            system_template="user_modeler_system.j2",
            user_template="user_modeler_user.j2",
            context={
                "turn_index": data.turn_index,
                "facts": prior.facts,
                "hypotheses": prior.hypotheses,
                "prior_completeness": prior.completeness.model_dump(mode="json"),
                "prior_user_state": prior.user_state.model_dump(mode="json"),
                "prior_contradictions": [c.model_dump(mode="json") for c in prior.contradictions],
                "recent_turns": data.recent_turns[-_MAX_RECENT_TURNS:],
                "intent": data.intent,
                "user_message": data.user_message,
            },
            output_model=UserModelerOutput,
            fallback=fallback,
            turn_id=turn_id,
            user_id=user_id,
            log_input={"turn_index": data.turn_index, "num_facts": len(prior.facts)},
        )
        if result.fallback_reason is not None:
            return result, prior, []
        view = merge_view(prior, result.value, data.turn_index)
        new = view.contradictions[len(prior.contradictions) :]
        return result, view, new


class UserModelerAudit(Agent):
    """Periodic audit of the user model (off the critical path)."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``user_modeler_audit`` model config."""
        super().__init__("user_modeler_audit", factory)

    @staticmethod
    def is_due(turn_index: int) -> bool:
        """Run at session start and every ``AUDIT_EVERY_TURNS`` turns."""
        return turn_index % AUDIT_EVERY_TURNS == 0

    async def run(self, view: UserView, *, user_id: UUID | None = None) -> list[AuditFinding]:
        """Return prioritised findings (empty on failure)."""
        result = await self.run_structured(
            system_template="user_modeler_audit_system.j2",
            user_template="user_modeler_audit_user.j2",
            context={"user_view": view.model_dump(mode="json", exclude={"open_questions_queue"})},
            output_model=AuditOutput,
            fallback=AuditOutput,
            user_id=user_id,
            log_input={"num_facts": len(view.facts), "num_hypotheses": len(view.hypotheses)},
        )
        return sorted(result.value.findings, key=lambda f: f.priority)[:5]
