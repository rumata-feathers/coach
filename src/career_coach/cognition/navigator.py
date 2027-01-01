"""Navigator: picks this turn's move (SPEC_v2 §4.5, amended by docs/v2_review.md §3).

Milestone A runs the Navigator as pure rules with no LLM call. The rules, in
priority order:

1. ``checkpoint``: confusion (from turn 3 on, and only when the Session
   Theorist did not fall back) or 10 turns without one, never sooner than 5
   turns after the last. Both kinds of checkpoint wait while an explicit
   request is unmet: deliver first, then check in.
2. ``calibrated_partial``: the user asked to stop being questioned. Placed
   ahead of the elicitation rules because SPEC_v2 calls "stop asking, just
   tell me" critical.
2b. Deliver an explicit, still-unmet request (the 2026-12-11 replay showed
   students asking for the same chart four or five times while being
   probed): ``deliberate`` for research asks, which runs the research flow
   with citations and charts, else ``answer_grounded``.
3. ``elicit`` a reactive re-examination card.
4. ``elicit`` the highest-priority unprobed core dimension when too many are
   unprobed (two in Coach mode, three in Researcher mode).
5. ``deliberate`` a ``decide`` turn once the core is covered, enough facts
   are known and the user knows the landscape (Researcher mode waives the
   last condition).
6. ``calibrated_partial`` for a ``decide`` turn that is not ready yet. The
   spec's ``landscape_map`` branch waits for Milestone B.
7. ``answer_grounded`` for everything else, breadth-first.

Two rules added with the career-tree Explorer (docs/explorer.md):

* A message that asks what exists in the job market skips 1-7 and becomes
  ``landscape_map`` (:meth:`Navigator.explore`), at the level the
  Understander read.
* Rules 3 and 4 stop once two of the last five replies were questions. An
  ``explore`` turn then gets the map instead, and other turns get an answer.

When cognition itself fails, :func:`fallback_directive` returns an
``elicit`` Directive: asking is the safe move, a confident answer is not.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from career_coach.models.cognition import (
    CORE_DIMENSIONS,
    DIMENSION_PRIORITY,
    Dimension,
    SessionTheory,
    UserView,
)
from career_coach.models.directive import (
    Directive,
    DirectiveScope,
    Mode,
    VoiceConstraints,
)
from career_coach.models.intent import IntentPacket, TopicLevel

CHECKPOINT_EVERY_TURNS = 10
CHECKPOINT_MIN_GAP = 5
CONFUSION_MIN_TURN = 3
DELIBERATE_MIN_FACTS = 5
MAX_QUESTION_TURNS = 2

TargetLength = Literal["short", "medium", "long"]


class NavigatorInput(BaseModel):
    """Everything the Navigator reads for one turn."""

    intent: IntentPacket
    session_theory: SessionTheory
    theory_is_fallback: bool = False
    user_view: UserView
    turn_index: int = Field(default=0, ge=0)
    turns_since_checkpoint: int = Field(default=0, ge=0)
    session_mode: Mode = "coach"
    question_turns: int = Field(
        default=0, ge=0, description="Recent replies that were only a question."
    )


class Navigator:
    """Deterministic move selection. Stateless; share one instance."""

    def decide(self, data: NavigatorInput) -> Directive:
        """Return the Directive for this turn."""
        theory = data.session_theory
        view = data.user_view
        mode = data.session_mode
        ask = data.intent.specific_ask

        # Rule 1: checkpoint.
        gap_ok = data.turns_since_checkpoint >= CHECKPOINT_MIN_GAP
        confused = (
            theory.unmet_request is None
            and theory.confusion_flag
            and not data.theory_is_fallback
            and data.turn_index >= CONFUSION_MIN_TURN
        )
        overdue = (
            data.turns_since_checkpoint >= CHECKPOINT_EVERY_TURNS and theory.unmet_request is None
        )
        if gap_ok and (confused or overdue):
            reason = "confusion flag" if confused else f"{data.turns_since_checkpoint} turns"
            return Directive(
                mode=mode,
                move="checkpoint",
                scope=DirectiveScope(primary_question=ask),
                voice_constraints=VoiceConstraints(
                    target_length="medium", ban_advice_verbs=True, name_gaps=True
                ),
                rationale=f"Checkpoint due ({reason}); play back our read of the user.",
                confidence=0.9,
                rule="checkpoint_confusion" if confused else "checkpoint_interval",
            )

        # Rule 2: the user asked for answers, not questions.
        if theory.user_waved_off_questions:
            return self._partial(
                data, rule="waved_off", rationale="User asked to stop being questioned."
            )

        # Rule 2b: an explicit request we have not delivered yet.
        if theory.unmet_request:
            # Only data-and-sources asks need the research flow; landscape_map
            # (Milestone B) will take the breadth asks.
            research = data.intent.turn_intent == "research"
            return Directive(
                mode=mode,
                move="deliberate" if research else "answer_grounded",
                scope=DirectiveScope(primary_question=theory.unmet_request),
                voice_constraints=VoiceConstraints(
                    target_length="long" if research or mode == "researcher" else "medium",
                    breadth_first=False,
                ),
                rationale="The user explicitly asked for this and has not had it yet.",
                confidence=0.85,
                rule="explicit_research" if research else "explicit_request",
            )

        asked_enough = data.question_turns >= MAX_QUESTION_TURNS
        if asked_enough and data.intent.turn_intent == "explore":
            return self.explore("market", [], ask, mode=mode, rule="asked_enough")

        # Rule 3: a reactive re-examination card.
        cards = view.reactive_cards()
        if cards and not asked_enough:
            card = cards[0]
            return Directive(
                mode=mode,
                move="elicit",
                scope=DirectiveScope(
                    primary_question=card.question,
                    dimension_to_probe=card.dimension,
                    card_id=card.card_id,
                ),
                voice_constraints=self._elicit_voice(),
                open_questions_to_carry=[card.question],
                rationale="A contradiction in the user model needs resolving first.",
                confidence=0.85,
                rule="reactive_card",
            )

        # Rule 4: too much of the core is unprobed.
        unprobed_core = view.completeness.not_probed(CORE_DIMENSIONS)
        threshold = 3 if mode == "researcher" else 2
        if len(unprobed_core) >= threshold and not asked_enough:
            dim = unprobed_core[0]
            question = self._question_for(view, dim)
            return Directive(
                mode=mode,
                move="elicit",
                scope=DirectiveScope(primary_question=ask, dimension_to_probe=dim),
                voice_constraints=self._elicit_voice(),
                open_questions_to_carry=[question] if question else [],
                rationale=(f"{len(unprobed_core)} core dimensions unprobed; probing {dim} first."),
                confidence=0.8,
                rule="core_unprobed",
            )

        # Rules 5 and 6: decision turns.
        if data.intent.turn_intent == "decide":
            aware = theory.user_demonstrated_landscape_awareness or mode == "researcher"
            ready = not unprobed_core and len(view.facts) >= DELIBERATE_MIN_FACTS and aware
            if ready:
                return Directive(
                    mode=mode,
                    move="deliberate",
                    scope=DirectiveScope(primary_question=ask),
                    voice_constraints=VoiceConstraints(
                        target_length="long" if mode == "researcher" else "medium"
                    ),
                    rationale="Decision turn with the core covered and the landscape known.",
                    confidence=0.75,
                    rule="deliberate_ready",
                )
            return self._partial(
                data,
                rule="decide_not_ready",
                rationale="Decision asked before we understand enough; answer partially.",
            )

        # Rule 7: default grounded answer, carrying one open question in Coach
        # mode until we have asked enough.
        may_ask = mode == "coach" and not asked_enough
        carry = [q.question for q in view.top_questions(1)] if may_ask else []
        quick = data.intent.budget_hint == "quick"
        return Directive(
            mode=mode,
            move="answer_grounded",
            scope=DirectiveScope(primary_question=ask),
            voice_constraints=VoiceConstraints(
                target_length=self._length(mode, quick=quick),
                breadth_first=True,
                ban_advice_verbs=data.intent.turn_intent == "vent",
                must_carry_questions=1 if carry else 0,
            ),
            open_questions_to_carry=carry,
            rationale="Direct answer grounded in what we know.",
            confidence=0.7,
            rule="quick_answer" if quick else "default_answer",
        )

    def explore(
        self,
        level: TopicLevel,
        path: list[str],
        ask: str,
        *,
        needs_facts: bool = False,
        mode: Mode = "coach",
        rule: str | None = None,
    ) -> Directive:
        """Open one level of the career tree. Needs no cognition state."""
        deep = level in ("role", "apply")
        return Directive(
            mode=mode,
            move="landscape_map",
            scope=DirectiveScope(
                primary_question=ask,
                landscape_required=True,
                topic_level=level,
                topic_path=path,
                needs_facts=needs_facts,
            ),
            voice_constraints=VoiceConstraints(
                target_length="medium" if deep else "short", breadth_first=not deep
            ),
            rationale=f"The student asked what exists at {level} level; show that level only.",
            confidence=0.85,
            rule=rule or f"explore_{level}",
        )

    # ------------------------------------------------------------------ helpers

    def _partial(self, data: NavigatorInput, *, rule: str, rationale: str) -> Directive:
        view = data.user_view
        gaps = view.completeness.not_probed()
        asked_enough = data.question_turns >= MAX_QUESTION_TURNS
        carry = [] if asked_enough else [q.question for q in view.top_questions(1)]
        return Directive(
            mode=data.session_mode,
            move="calibrated_partial",
            scope=DirectiveScope(
                primary_question=data.intent.specific_ask,
                dimension_to_probe=gaps[0] if gaps else None,
            ),
            voice_constraints=VoiceConstraints(
                target_length=self._length(data.session_mode, quick=False),
                name_gaps=True,
                must_carry_questions=0 if rule == "waved_off" else min(1, len(carry)),
            ),
            open_questions_to_carry=[] if rule == "waved_off" else carry,
            rationale=rationale,
            confidence=0.7,
            rule=rule,
        )

    @staticmethod
    def _elicit_voice() -> VoiceConstraints:
        return VoiceConstraints(
            target_length="short",
            breadth_first=False,
            ban_advice_verbs=True,
            must_carry_questions=1,
        )

    @staticmethod
    def _length(mode: Mode, *, quick: bool) -> TargetLength:
        if mode == "researcher":
            return "long"
        return "short" if quick else "medium"

    @staticmethod
    def _question_for(view: UserView, dim: Dimension) -> str | None:
        for q in view.top_questions(len(view.open_questions_queue)):
            if q.dimension == dim:
                return q.question
        return None


def fallback_directive(
    *,
    reason: str,
    specific_ask: str,
    view: UserView | None = None,
    mode: Mode = "coach",
) -> Directive:
    """The safe Directive used when any cognition step fails: ``elicit``."""
    gaps = view.completeness.not_probed() if view is not None else list(DIMENSION_PRIORITY)
    return Directive(
        mode=mode,
        move="elicit",
        scope=DirectiveScope(
            primary_question=specific_ask,
            dimension_to_probe=gaps[0] if gaps else None,
        ),
        voice_constraints=Navigator._elicit_voice(),
        rationale="Cognition failed; asking is the safe move.",
        confidence=0.3,
        rule="fallback",
        fallback_reason=reason,
    )
