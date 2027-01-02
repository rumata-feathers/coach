"""Blind comparison of two versions of the coach on the same invented person (docs/atlas.md).

Someone marks a mixed list of suggestions without seeing which version made which. Both
versions put in the same number, so a version does not win by drawing a bigger map.
"""

from __future__ import annotations

import random
from math import sqrt
from statistics import mean, stdev
from typing import Any, Literal

from pydantic import BaseModel, Field

from career_coach.atlas.answers import Check, checks
from career_coach.atlas.models import CareerMap, gist
from career_coach.atlas.people import Recording, Suggestion, people, recording, versions
from career_coach.db import get_pool

FLOW = "compare"
_EACH = 6  # suggestions from each version: about two minutes of reading for both
_READINGS = 4
_ENOUGH = 8  # rounds before anything is called

Mark = Literal["more", "less"]


class Reading(BaseModel):
    """What one version understood about the person."""

    side: int
    lines: list[str]


class Round(BaseModel):
    """One person, with both versions' suggestions mixed together."""

    person: str
    name: str
    age: int
    story: str
    said: list[str]
    sides: list[str] = Field(..., description="The versions. The page never shows them early.")
    suggestions: list[Suggestion]
    readings: list[Reading] = Field(default_factory=list)


class Marks(BaseModel):
    """What someone made of a round."""

    person: str = Field(..., max_length=40)
    sides: list[str] = Field(..., min_length=2, max_length=2)
    shown: list[str] = Field(..., min_length=1, max_length=2 * _EACH)
    marks: dict[str, Mark] = Field(default_factory=dict, max_length=2 * _EACH)
    reading: int | None = Field(default=None, ge=0, le=1, description="The side that is right.")
    rater: str = Field(default="", max_length=40, description="Random, kept in the browser.")


class Score(BaseModel):
    """How one version did in one round."""

    version: str
    shown: int = 0
    more: int = 0
    less: int = 0

    @property
    def share(self) -> float:
        """From -1, everything turned down, to 1, everything liked."""
        return (self.more - self.less) / self.shown if self.shown else 0.0


class Standing(BaseModel):
    """Two versions against each other, over all rounds."""

    newer: Score
    older: Score
    rounds: int
    readings: dict[str, int] = Field(description="How often each version's reading was picked.")
    better: str = Field(default="", description="Empty while it is too close to call.")


class Results(BaseModel):
    """Everything known about which version is better."""

    standings: list[Standing]
    checks: list[Check]


def ranked(chat: Recording) -> list[Suggestion]:
    """The jobs a version would put first, best first, as it scored them itself."""
    if chat.options or not chat.turns or "map" not in chat.turns[-1].packet:
        return chat.options
    saved = chat.turns[-1].packet["map"]
    own = saved.get("scores") or {}
    jobs = [(k, b) for k, b in saved["branches"] if b["kind"] != "area" and not b["refused_with"]]
    # Before v5.3 there were no scores, and the page went by fit.
    jobs.sort(key=lambda kb: -(own.get(kb[0], kb[1]["fit"]) or 0))
    return [Suggestion(name=b["name"], parent=b["parent"], why=b["why"]) for _, b in jobs]


def comparable(person_id: str) -> list[str]:
    """The versions that suggested something to this person, oldest first."""
    return [v for v in versions(person_id) if ranked(recording(person_id, v))]


def _tops(person_id: str, sides: list[str]) -> list[list[Suggestion]]:
    """The best suggestions of each side, as many from one as from the other."""
    lists = [ranked(recording(person_id, v)) for v in sides]
    return [each[: min(_EACH, *map(len, lists))] for each in lists]


def draw(person_id: str, rng: random.Random) -> Round:
    """Someone's newest version against an older one, in random order."""
    newest, *older = reversed(comparable(person_id))
    sides = [newest, rng.choice(older)]
    rng.shuffle(sides)
    tops = _tops(person_id, sides)
    mixed: dict[frozenset[str], Suggestion] = {}
    for one in rng.sample([s for top in tops for s in top], sum(map(len, tops))):
        mixed.setdefault(gist(one.name), one)
    readings = [Reading(side=i, lines=_understood(person_id, v)) for i, v in enumerate(sides)]
    person = people()[person_id]
    return Round(
        person=person.id,
        name=person.name,
        age=person.age,
        story=person.story,
        said=person.messages,
        sides=sides,
        suggestions=list(mixed.values()),
        readings=readings if all(r.lines for r in readings) else [],
    )


def _understood(person_id: str, version: str) -> list[str]:
    """The readings of the person on a version's map, the surest first."""
    turns = recording(person_id, version).turns
    saved = turns[-1].packet.get("map") if turns else None
    if not saved:
        return []
    drawn = CareerMap.model_validate({"reasons": dict(saved["reasons"])})
    sure = [r for r in drawn.reasons.values() if r.standing != "wrong" and r.pulls]
    sure.sort(key=lambda r: (r.standing != "said", -len(r.quotes)))
    return [r.reading or r.name for r in sure[:_READINGS]]


def scored(marks: Marks) -> list[Score]:
    """What the marks say about each version. A suggestion both made counts for both."""
    shown = {gist(n) for n in marks.shown}
    verdicts = {gist(n): m for n, m in marks.marks.items()}
    found = []
    for version, top in zip(marks.sides, _tops(marks.person, marks.sides), strict=True):
        names = {gist(s.name) for s in top} & shown
        given = [verdicts.get(n) for n in names]
        found.append(
            Score(
                version=version,
                shown=len(names),
                more=given.count("more"),
                less=given.count("less"),
            )
        )
    return found


async def save(marks: Marks) -> list[Score]:
    """Keep the marks as a turn of a new test user: no table of its own."""
    scores = scored(marks)
    packet: dict[str, Any] = {
        **marks.model_dump(),
        "scores": [s.model_dump() for s in scores],
        "reading": "" if marks.reading is None else marks.sides[marks.reading],
    }
    pool = await get_pool()
    async with pool.acquire() as conn, conn.transaction():
        user_id = await conn.fetchval(
            "INSERT INTO users (display_name, is_test) VALUES ('Blind comparison', TRUE)"
            " RETURNING user_id"
        )
        session_id = await conn.fetchval(
            "INSERT INTO sessions (user_id) VALUES ($1) RETURNING session_id", user_id
        )
        await conn.execute(
            """
            INSERT INTO turns (session_id, user_id, turn_index, intent_packet, flow_used)
            VALUES ($1, $2, 0, $3::jsonb, $4)
            """,
            session_id,
            user_id,
            packet,
            FLOW,
        )
    return scores


async def results() -> Results:
    """Every pair of versions that has been compared, and the check against hidden answers."""
    pool = await get_pool()
    async with pool.acquire() as conn:
        rows = await conn.fetch(
            "SELECT intent_packet FROM turns WHERE flow_used = $1 ORDER BY created_at", FLOW
        )
    rounds: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        older, newer = sorted(row["intent_packet"]["sides"], key=_number)
        rounds.setdefault((newer, older), []).append(row["intent_packet"])
    return Results(
        standings=[standing(newer, older, found) for (newer, older), found in rounds.items()],
        checks=checks(),
    )


def _number(version: str) -> list[int]:
    return [int(n) for n in version[1:].split(".")]


def standing(newer: str, older: str, rounds: list[dict[str, Any]]) -> Standing:
    """Add rounds up, and name a winner only when chance is an unlikely explanation."""
    total = {v: Score(version=v) for v in (newer, older)}
    leads = []
    for packet in rounds:
        one = {s["version"]: Score.model_validate(s) for s in packet["scores"]}
        leads.append(one[newer].share - one[older].share)
        for version, score in one.items():
            for field in ("shown", "more", "less"):
                setattr(
                    total[version], field, getattr(total[version], field) + getattr(score, field)
                )
    better = ""
    if len(leads) >= _ENOUGH:
        lead, doubt = mean(leads), 2 * stdev(leads) / sqrt(len(leads))
        if abs(lead) > doubt:
            better = newer if lead > 0 else older
    picked = [p.get("reading") for p in rounds]
    return Standing(
        newer=total[newer],
        older=total[older],
        rounds=len(rounds),
        readings={v: picked.count(v) for v in (newer, older)},
        better=better,
    )
