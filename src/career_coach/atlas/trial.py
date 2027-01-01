"""Runs systems on fixed conversations and has them judged blind. Offline only."""

from __future__ import annotations

import random
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, TypeAdapter

from career_coach.agents.base import Agent
from career_coach.atlas.models import CareerMap, Exchange, TurnResult, TurnView
from career_coach.atlas.systems import System
from career_coach.llm.factory import LLMFactory


class Case(BaseModel):
    """A person whose messages are fixed, with what a good mentor should manage."""

    id: str
    about: str
    added: list[str] = Field(default_factory=list)
    messages: list[str]
    checks: list[str]


class Run(BaseModel):
    """One system's whole conversation."""

    system: str
    case: str
    turns: list[TurnResult] = Field(default_factory=list)


class CheckMark(BaseModel):
    """Whether one system passed one check."""

    check: int
    passed: bool
    evidence: str = ""


class Marked(BaseModel):
    """The judge on one system."""

    label: str
    checks: list[CheckMark] = Field(default_factory=list)
    reasons: int = Field(..., ge=1, le=10, description="Catching the why behind a mention.")
    branches: int = Field(..., ge=1, le=10, description="Quality and variety.")
    keeps: int = Field(..., ge=1, le=10, description="Nothing they liked gets lost.")
    holds: int = Field(..., ge=1, le=10, description="A view that moves only for a reason.")
    talk: int = Field(..., ge=1, le=10, description="Would they keep talking to it?")
    worst: str = Field(default="", description="The worst mistake, with a quote.")


class Verdict(BaseModel):
    """The judge on all systems, who cannot tell which is which."""

    systems: list[Marked]
    best_first: list[str]
    why: str = ""


class Show(BaseModel):
    """One conversation as the judge sees it."""

    label: str
    exchanges: list[Exchange]
    map: CareerMap


class TrialInput(BaseModel):
    """Everything the judge reads."""

    case: Case
    shows: list[Show]


class AtlasJudge(Agent):
    """Compares conversations blind, on a different model from the systems."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``atlas_judge`` model config."""
        super().__init__("atlas_judge", factory)

    async def run(self, data: TrialInput) -> Verdict:
        """Judge, or raise: an invented verdict would be worse than none."""

        def no_verdict() -> Verdict:
            raise RuntimeError("the judge gave no usable verdict")

        result = await self.run_structured(
            system_template="atlas_judge.j2",
            user_template="atlas_judge_user.j2",
            context={"d": data},
            output_model=Verdict,
            fallback=no_verdict,
        )
        return result.value


def load_cases(path: Path) -> list[Case]:
    """Read cases from a YAML file."""
    return TypeAdapter(list[Case]).validate_python(yaml.safe_load(path.read_text()))


async def converse(name: str, system: System, case: Case) -> Run:
    """Take one person's messages through one system."""
    run = Run(system=name, case=case.id)
    history: list[Exchange] = []
    drawn, whisper = CareerMap(), ""
    for message in case.messages:
        view = TurnView(
            message=message,
            history=list(history),
            map=drawn,
            added=case.added,
            whisper=whisper,
        )
        result = await system.turn(view)
        run.turns.append(result)
        drawn, whisper = result.map, result.whisper
        history.append(Exchange(student=message, mentor=result.reply))
    return run


async def judge_blind(
    judge: AtlasJudge, case: Case, runs: list[Run], rng: random.Random
) -> Verdict:
    """Shuffle, hide the names, judge, and put the names back."""
    order = rng.sample(runs, len(runs))
    names = {chr(ord("P") + i): run.system for i, run in enumerate(order)}
    shows = [
        Show(
            label=label,
            exchanges=[
                Exchange(student=m, mentor=t.reply)
                for m, t in zip(case.messages, run.turns, strict=False)
            ],
            map=run.turns[-1].map,
        )
        for label, run in zip(names, order, strict=True)
    ]
    verdict = await judge.run(TrialInput(case=case, shows=shows))
    return verdict.model_copy(
        update={
            "systems": [
                m.model_copy(update={"label": names.get(m.label, m.label)}) for m in verdict.systems
            ],
            "best_first": [names.get(x, x) for x in verdict.best_first],
        }
    )
