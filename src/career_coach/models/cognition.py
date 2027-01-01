"""Typed outputs of the v2 cognition layer (SPEC_v2 §4, docs/v2_review.md §3).

Cognition agents produce these objects and nothing else: no user-facing prose
(SPEC_v2 principle 8). Every object here is persisted as a full JSONB
snapshot per turn (principle 10).
"""

from __future__ import annotations

import re
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field, field_validator

from career_coach.models.user_model import Hypothesis

CoverageState = Literal["not_probed", "partial", "sufficient", "contradictory"]

Dimension = Literal[
    "todays_driver",
    "current_path_belief",
    "values_articulated",
    "interests_energy",
    "strengths_evidence",
    "constraints_surfaced",
    "alternatives_considered",
]
"""Completeness dimensions, in default elicitation priority order (SPEC_v2 §10,
widened with ``interests_energy`` and ``strengths_evidence`` for the
self-discovery framing)."""

DIMENSION_PRIORITY: tuple[Dimension, ...] = (
    "todays_driver",
    "current_path_belief",
    "values_articulated",
    "interests_energy",
    "strengths_evidence",
    "constraints_surfaced",
    "alternatives_considered",
)

CORE_DIMENSIONS: tuple[Dimension, ...] = (
    "todays_driver",
    "current_path_belief",
    "values_articulated",
    "interests_energy",
)
"""Dimensions whose absence makes advice premature (Navigator rule 3)."""

ConvoArc = Literal["opening", "exploring", "narrowing", "stuck", "wrapping"]


class Coverage(BaseModel):
    """How well one dimension of the user is understood."""

    state: CoverageState = "not_probed"
    last_evidence_turn: int | None = None
    notes: str = ""


class CompletenessVector(BaseModel):
    """Coverage of each dimension we need before advice is defensible."""

    todays_driver: Coverage = Field(default_factory=Coverage)
    current_path_belief: Coverage = Field(default_factory=Coverage)
    values_articulated: Coverage = Field(default_factory=Coverage)
    interests_energy: Coverage = Field(default_factory=Coverage)
    strengths_evidence: Coverage = Field(default_factory=Coverage)
    constraints_surfaced: Coverage = Field(default_factory=Coverage)
    alternatives_considered: Coverage = Field(default_factory=Coverage)

    def get(self, dimension: Dimension) -> Coverage:
        """Return the coverage for ``dimension``."""
        value: Coverage = getattr(self, dimension)
        return value

    def not_probed(self, among: tuple[Dimension, ...] = DIMENSION_PRIORITY) -> list[Dimension]:
        """Dimensions in ``among`` still at ``not_probed``, in priority order."""
        return [d for d in among if self.get(d).state == "not_probed"]

    def count_at_least(self, state: CoverageState) -> int:
        """Number of dimensions at ``state`` or better (``contradictory`` excluded)."""
        order = {"not_probed": 0, "partial": 1, "sufficient": 2}
        threshold = order.get(state, 0)
        return sum(
            1
            for d in DIMENSION_PRIORITY
            if self.get(d).state in order and order[self.get(d).state] >= threshold
        )


class MentalStateClaim(BaseModel):
    """One inferred element of the user's mental state, with its basis."""

    claim: str = Field(..., min_length=1)
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    evidence: str = ""


class UserState(BaseModel):
    """Per-turn theory-of-mind read of the user (docs/v2_review.md finding 5).

    What the user currently believes, wants, intends and feels, each grounded
    in something they said. Producers condition on this; it is never shown
    verbatim to the user.
    """

    believes: list[MentalStateClaim] = Field(default_factory=list)
    wants: list[MentalStateClaim] = Field(default_factory=list)
    intends: list[MentalStateClaim] = Field(default_factory=list)
    feels: list[MentalStateClaim] = Field(default_factory=list)


class OpenQuestion(BaseModel):
    """A question the system should ask at some point, ranked by priority."""

    question: str = Field(..., min_length=1)
    dimension: Dimension | None = None
    priority: int = Field(default=5, ge=1, le=10, description="1 = ask first.")
    source: Literal["reactive", "audit", "modeler"] = "modeler"
    card_id: UUID | None = None


class Correction(BaseModel):
    """A moment where the user corrected the system's read of them."""

    turn_index: int
    what_we_thought: str
    what_user_said: str


class Contradiction(BaseModel):
    """An unresolved tension between two things we believe about the user."""

    summary: str = Field(..., min_length=1)
    first_seen_turn: int
    target_hypothesis_id: UUID | None = None
    target_fact_key: str | None = None
    suggested_question: str | None = Field(
        default=None, description="A gentle question that lets the user resolve the tension."
    )


class UserView(BaseModel):
    """Consolidated per-turn model of the user (SPEC_v2 §4.3)."""

    facts: dict[str, Any] = Field(default_factory=dict)
    hypotheses: list[Hypothesis] = Field(default_factory=list)
    completeness: CompletenessVector = Field(default_factory=CompletenessVector)
    user_state: UserState = Field(default_factory=UserState)
    open_questions_queue: list[OpenQuestion] = Field(default_factory=list)
    recent_corrections: list[Correction] = Field(default_factory=list)
    contradictions: list[Contradiction] = Field(default_factory=list)

    def top_questions(self, n: int = 3) -> list[OpenQuestion]:
        """Highest-priority open questions, reactive cards first."""
        ranked = sorted(
            self.open_questions_queue,
            key=lambda q: (q.source != "reactive", q.priority),
        )
        return ranked[:n]

    def without_asked(self, replies: list[str]) -> UserView:
        """Drop open questions the coach already put to the student in ``replies``."""
        asked = [_question_words(q) for text in replies for q in _QUESTION.findall(text)]
        kept = [
            q
            for q in self.open_questions_queue
            if not any(_same_question(_question_words(q.question), a) for a in asked)
        ]
        return self.model_copy(update={"open_questions_queue": kept})

    def reactive_cards(self) -> list[OpenQuestion]:
        """Open questions raised by a contradiction (Navigator rule 2)."""
        return [q for q in self.open_questions_queue if q.source == "reactive"]


_QUESTION = re.compile(r"[^.!?\n]*\?")
_SAME_QUESTION = 0.6


def _question_words(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z']+", text.lower().replace("\u2019", "'")))


def _same_question(a: frozenset[str], b: frozenset[str]) -> bool:
    """True when two questions share most of their words (Jaccard overlap)."""
    return bool(a and b) and len(a & b) / len(a | b) >= _SAME_QUESTION


class SessionTheory(BaseModel):
    """What this conversation is really about (SPEC_v2 §4.2)."""

    what_user_came_in_for: str = ""
    what_seems_actually_at_stake: str = ""
    confidence: float = Field(default=0.3, ge=0.0, le=1.0)
    convo_arc: ConvoArc = "opening"
    user_demonstrated_landscape_awareness: bool = False
    user_waved_off_questions: bool = Field(
        default=False,
        description="User explicitly asked to stop being questioned and get an answer.",
    )
    confusion_signals: list[str] = Field(
        default_factory=list, description="Signs that we misunderstand the user."
    )
    coach_miss_signals: list[str] = Field(
        default_factory=list,
        description="Turns where the coach failed to deliver what was asked. Not confusion.",
    )
    unmet_request: str | None = Field(
        default=None, description="An explicit ask the coach has not delivered yet."
    )
    last_updated_turn: int = 0

    @field_validator("unmet_request", mode="before")
    @classmethod
    def _blank_is_none(cls, value: object) -> object:
        """Models often write "" or "null" for "no request"."""
        if isinstance(value, str) and value.strip().lower() in ("", "null", "none"):
            return None
        return value

    @property
    def confusion_flag(self) -> bool:
        """SPEC_v2 §11, conditions 1 and 2."""
        return self.confidence < 0.4 or len(self.confusion_signals) >= 2


class ReExaminationCard(BaseModel):
    """A contradiction turned into a question for a future turn (SPEC_v2 §9.2)."""

    card_id: UUID | None = None
    user_id: UUID
    triggered_by_turn: UUID | None = None
    contradiction_summary: str
    target_hypothesis_id: UUID | None = None
    target_fact_key: str | None = None
    suggested_question: str = Field(..., min_length=1)


class AuditFinding(BaseModel):
    """One prioritised gap from the periodic User Modeler audit (SPEC_v2 §9.3)."""

    finding_id: UUID | None = None
    dimension: Dimension | None = None
    priority: int = Field(default=5, ge=1, le=10)
    suggested_question: str = Field(..., min_length=1)
