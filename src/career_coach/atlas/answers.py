"""Checks a recorded map against the person's hidden answer (docs/atlas.md).

Likes reward what is familiar. This looks at the other half: whether the map found the real
reason, opened the less obvious directions, and kept out of the easy mistake.
"""

from __future__ import annotations

from functools import lru_cache

from pydantic import BaseModel, Field

from career_coach.agents.base import Agent
from career_coach.atlas.models import slug
from career_coach.atlas.people import FOLDER, Answer, Person, Recording, Suggestion, people
from career_coach.llm.factory import LLMFactory


class Direction(BaseModel):
    """One direction the map should have opened."""

    direction: int = Field(..., description="Its number in the list.")
    shown_by: str = Field(default="", description="The suggestion that opens it, word for word.")


class Judgement(BaseModel):
    """What the judge says."""

    drive_found: bool
    drive_evidence: str = ""
    directions: list[Direction]
    fell_for_trap: bool
    trap_evidence: str = ""


class AnswerInput(BaseModel):
    """What the judge reads: the answer, and what the version made of the person."""

    person: Person
    readings: list[str]
    suggestions: list[Suggestion]


class Check(BaseModel):
    """One version against all hidden answers."""

    version: str
    people: int = 0
    drives: int = 0
    opened: int = 0
    directions: int = 0
    traps: int = 0


class AnswerJudge(Agent):
    """Compares a map with the hidden answer, on a different model from the coach."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``atlas_judge`` model config."""
        super().__init__("atlas_judge", factory)

    async def run(self, data: AnswerInput) -> Judgement:
        """Judge, or raise: an invented verdict would be worse than none."""

        def no_verdict() -> Judgement:
            raise RuntimeError("the judge gave no usable verdict")

        result = await self.run_structured(
            system_template="answer_judge.j2",
            user_template="answer_judge_user.j2",
            context={"d": data},
            output_model=Judgement,
            fallback=no_verdict,
        )
        return result.value


def opened(answer: Answer, found: Judgement, offered: list[Suggestion]) -> set[int]:
    """Directions opened by a suggestion that is really there, whatever the judge claims."""
    names = {slug(n) for s in offered for n in (s.name, s.parent) if n}
    return {
        d.direction
        for d in found.directions
        if slug(d.shown_by) in names and 1 <= d.direction <= len(answer.should_open)
    }


def readings(chat: Recording) -> list[str]:
    """What a version wrote about the person; for v2, which kept none, its replies."""
    saved = chat.turns[-1].packet.get("map") if chat.turns else None
    if not saved:
        return [t.mentor for t in chat.turns]
    return [f"{r['name']}: {r['reading']}" for _, r in saved["reasons"] if r["standing"] != "wrong"]


class Checked(BaseModel):
    """One person's check as it is kept beside the recording."""

    person: str
    judgement: Judgement
    opened: int
    directions: int


@lru_cache
def checks() -> list[Check]:
    """Totals for every version that was checked."""
    found = []
    for folder in sorted(FOLDER.glob("v*/checks")):
        total = Check(version=folder.parent.name)
        for file in folder.glob("*.json"):
            one = Checked.model_validate_json(file.read_text(encoding="utf-8"))
            if one.person not in people():
                continue
            total.people += 1
            total.drives += one.judgement.drive_found
            total.opened += one.opened
            total.directions += one.directions
            total.traps += one.judgement.fell_for_trap
        found.append(total)
    return found
