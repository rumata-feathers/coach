"""Central policy for what each agent sees of the user model (SPEC_v2 §8).

One place decides visibility so that, for example, the Critic never sees
hypotheses (it would reward name-dropping them) and the Researcher planner
never sees more than the handful of facts that shape a search.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from career_coach.models.cognition import SessionTheory, UserView
from career_coach.models.directive import ContextSlice

_HYPOTHESIS_MIN_CONFIDENCE = 0.5
_RESEARCH_FACT_KEYS = ("location", "education_stage", "financial_constraints", "time_horizon")
_WORLD_FACT_KEYS = (
    "education_stage",
    "education",
    "degree",
    "age",
    "location",
    "interests",
    "stated_interests",
)
_ELICITOR_TOP_QUESTIONS = 3


class Consumer(StrEnum):
    """Every agent that reads the user model."""

    CRITIC = "critic"
    RESEARCHER_PLANNER = "researcher_planner"
    COACH = "coach"
    SYNTHESIZER = "synthesizer"
    DEVILS_ADVOCATE = "devils_advocate"
    ELICITOR = "elicitor"
    NAVIGATOR = "navigator"
    PROFILER = "profiler"
    WORLD_MODELER = "world_modeler"
    SESSION_THEORIST = "session_theorist"
    CHECKPOINTER = "checkpointer"
    EXPLORER = "explorer"


def _pick(facts: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    return {k: v for k, v in facts.items() if k in keys}


def context_slice_for(
    consumer: Consumer,
    user_view: UserView,
    session_theory: SessionTheory | None = None,
) -> ContextSlice:
    """Return the slice of ``user_view`` that ``consumer`` may see."""
    uv = user_view
    confident = [h for h in uv.hypotheses if h.confidence >= _HYPOTHESIS_MIN_CONFIDENCE]

    if consumer is Consumer.CRITIC:
        return ContextSlice(facts=dict(uv.facts), recent_corrections=list(uv.recent_corrections))
    if consumer is Consumer.RESEARCHER_PLANNER:
        return ContextSlice(facts=_pick(uv.facts, _RESEARCH_FACT_KEYS))
    if consumer is Consumer.COACH:
        return ContextSlice(
            facts=dict(uv.facts),
            hypotheses=confident,
            recent_corrections=list(uv.recent_corrections),
            user_state=uv.user_state,
            open_questions=uv.top_questions(_ELICITOR_TOP_QUESTIONS),
            completeness=uv.completeness,
        )
    if consumer is Consumer.SYNTHESIZER:
        return ContextSlice(
            facts=dict(uv.facts),
            hypotheses=confident,
            recent_corrections=list(uv.recent_corrections),
            contradictions=list(uv.contradictions),
        )
    if consumer is Consumer.DEVILS_ADVOCATE:
        return ContextSlice(
            facts=dict(uv.facts),
            hypotheses=list(uv.hypotheses),
            contradictions=list(uv.contradictions),
        )
    if consumer is Consumer.ELICITOR:
        return ContextSlice(
            completeness=uv.completeness,
            open_questions=uv.top_questions(_ELICITOR_TOP_QUESTIONS),
            recent_corrections=list(uv.recent_corrections),
            user_state=uv.user_state,
            session_theory=session_theory,
        )
    if consumer is Consumer.EXPLORER:
        return ContextSlice(facts=dict(uv.facts), hypotheses=confident)
    if consumer is Consumer.PROFILER:
        return ContextSlice(facts=dict(uv.facts))
    if consumer is Consumer.WORLD_MODELER:
        return ContextSlice(facts=_pick(uv.facts, _WORLD_FACT_KEYS))
    if consumer is Consumer.SESSION_THEORIST:
        return ContextSlice(
            facts=dict(uv.facts),
            recent_corrections=list(uv.recent_corrections),
            contradictions=list(uv.contradictions),
        )
    # NAVIGATOR and CHECKPOINTER see everything.
    return ContextSlice(
        facts=dict(uv.facts),
        hypotheses=list(uv.hypotheses),
        completeness=uv.completeness,
        user_state=uv.user_state,
        open_questions=list(uv.open_questions_queue),
        recent_corrections=list(uv.recent_corrections),
        contradictions=list(uv.contradictions),
        session_theory=session_theory,
    )
