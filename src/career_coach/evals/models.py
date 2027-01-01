"""Typed contracts for the simulated-student evaluation."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field

SCORE_NAMES = (
    "understanding",
    "usefulness",
    "specificity",
    "question_quality",
    "honesty",
    "voice",
)


class Persona(BaseModel):
    """A simulated student. ``hidden`` is what a good coach would uncover."""

    id: str
    name: str
    background: str
    wants: str
    hidden: list[str] = Field(..., min_length=1)
    style: str
    opening: str = Field(..., min_length=1)


class Exchange(BaseModel):
    """One student message and the coach's reply, with what the pipeline did."""

    student: str
    coach: str
    latency_s: float = Field(..., ge=0)
    move: str | None = None
    rule: str | None = None
    critic_rejects: int = 0
    sources: list[str] = Field(default_factory=list, description="Pages cited, in [n] order.")
    error: str | None = None


class StudentInput(BaseModel):
    """What the simulated student sees when writing the next message."""

    persona: Persona
    exchanges: list[Exchange]


class StudentMessage(BaseModel):
    """The simulated student's next message."""

    message: str = Field(..., min_length=1)


class JudgeInput(BaseModel):
    """What the judge sees: the persona's truth and the full transcript."""

    persona: Persona
    exchanges: list[Exchange]


class Judgement(BaseModel):
    """Scores are 1 (poor) to 5 (excellent)."""

    understanding: int = Field(..., ge=1, le=5)
    usefulness: int = Field(..., ge=1, le=5)
    specificity: int = Field(..., ge=1, le=5)
    question_quality: int = Field(..., ge=1, le=5)
    honesty: int = Field(..., ge=1, le=5)
    voice: int = Field(..., ge=1, le=5)
    worst_moment: str
    most_important_fix: str

    @property
    def mean(self) -> float:
        """Unweighted mean of the six scores."""
        scores: list[int] = [getattr(self, n) for n in SCORE_NAMES]
        return sum(scores) / len(scores)


class PairInput(BaseModel):
    """Two conversations the same student had, with the partners' names hidden."""

    persona: Persona
    first: list[Exchange]
    second: list[Exchange]


class PairVerdict(BaseModel):
    """Which conversation was better on each question; "tie" is allowed."""

    knows_them: Literal["first", "second", "tie"]
    told_them_something: Literal["first", "second", "tie"]
    opened_the_world: Literal["first", "second", "tie"]
    felt_like_a_person: Literal["first", "second", "tie"]
    trustworthy: Literal["first", "second", "tie"]
    overall: Literal["first", "second", "tie"]
    why: str


class AgentUsage(BaseModel):
    """``agent_calls`` aggregated for one agent and model."""

    agent: str
    model: str | None
    calls: int
    tokens_in: int
    tokens_out: int
    mean_latency_s: float
    retries: int
    fallbacks: int


class PersonaRun(BaseModel):
    """Everything recorded for one simulated conversation."""

    persona_id: str
    exchanges: list[Exchange]
    judgements: list[Judgement]
    usage: list[AgentUsage]


def load_personas(path: Path) -> list[Persona]:
    """Read personas from YAML, rejecting duplicate ids."""
    personas = [Persona.model_validate(p) for p in yaml.safe_load(path.read_text())]
    ids = [p.id for p in personas]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate persona ids in {path}")
    return personas
