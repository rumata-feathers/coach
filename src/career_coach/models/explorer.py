"""Typed contracts for the career-tree Explorer.

The Explorer answers "what is out there?" one branch at a time. Each level has
its own shape and length limit (:data:`LEVEL_RULES`), so depth only appears
once the student has reached a concrete job.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

from career_coach.models.agent_io import Citation, ResearchBrief
from career_coach.models.cognition_io import ProducerOutput
from career_coach.models.user_model import TurnSummary

ExploreLevel = Literal["market", "field", "branch", "role", "apply"]


class LevelRule(BaseModel):
    """What a reply at one level of the tree may contain."""

    max_words: int
    min_options: int
    max_options: int
    max_points: int
    researched: bool = Field(
        default=False, description="Look things up, show sources and run the Critic."
    )


LEVEL_RULES: dict[ExploreLevel, LevelRule] = {
    "market": LevelRule(max_words=140, min_options=4, max_options=6, max_points=0),
    "field": LevelRule(max_words=130, min_options=4, max_options=6, max_points=0),
    "branch": LevelRule(max_words=130, min_options=3, max_options=5, max_points=0),
    "role": LevelRule(max_words=190, min_options=2, max_options=3, max_points=4, researched=True),
    "apply": LevelRule(max_words=280, min_options=0, max_options=3, max_points=6, researched=True),
}


class ExploreOption(BaseModel):
    """One place the student can go next."""

    name: str = Field(..., min_length=1, max_length=60)
    line: str = Field(default="", description="One plain line on what it is.")


class ExplorePoint(BaseModel):
    """One labelled fact about a job or an application."""

    label: str = Field(..., min_length=1, max_length=40)
    text: str = Field(..., min_length=1)


class ExplorerDraft(BaseModel):
    """What the model writes. Code turns it into the reply."""

    lead: str = Field(..., min_length=1)
    points: list[ExplorePoint] = Field(default_factory=list)
    options: list[ExploreOption] = Field(default_factory=list)
    question: str = ""


class ExplorerInput(BaseModel):
    """Everything the Explorer reads for one turn."""

    level: ExploreLevel
    path: list[str] = Field(default_factory=list)
    user_message: str = Field(..., min_length=1)
    specific_ask: str
    user_facts: dict[str, Any] = Field(default_factory=dict)
    interests: list[str] = Field(
        default_factory=list, description="Confident hypotheses; they decide what comes first."
    )
    recent_turns: list[TurnSummary] = Field(default_factory=list)
    research: ResearchBrief | None = Field(
        default=None, description="Set when this reply must be backed by sources."
    )
    critic_feedback: str | None = None


class ExplorerOutput(ProducerOutput):
    """The rendered reply plus what the screen needs to make it tappable."""

    options: list[ExploreOption] = Field(default_factory=list)
    citations: list[Citation] = Field(default_factory=list)
