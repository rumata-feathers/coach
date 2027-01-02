"""Blind comparison: fair to both versions, and nobody is told early which is which."""

from __future__ import annotations

import json
import random
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from career_coach.api.main import create_app
from career_coach.atlas import answers, compare
from career_coach.atlas import people as cast
from career_coach.atlas.answers import Direction, Judgement, opened
from career_coach.atlas.compare import Marks, draw, scored, standing
from career_coach.atlas.people import Suggestion, people


def _map(names: list[str], fits: list[int]) -> dict[str, object]:
    branch = {"kind": "job", "parent": "", "refused_with": "", "why": "w"}
    reason = {"name": "Finding faults", "reading": "You like the hunt.", "standing": "said"}
    return {
        "reasons": [["finding-faults", reason]],
        "branches": [
            [n.lower(), {**branch, "name": n, "fit": f}] for n, f in zip(names, fits, strict=True)
        ],
    }


@pytest.fixture
def two_versions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Lena talked to v5, v5.10 and v2; v5.10 draws the bigger map."""
    shutil.copy(cast.FOLDER / "people.yaml", tmp_path)
    monkeypatch.setattr(cast, "FOLDER", tmp_path)
    monkeypatch.setattr(answers, "FOLDER", tmp_path)
    big = [f"Big{chr(65 + i)}" for i in range(12)]
    for version, drawn in {
        "v5": _map(["Shared", "Low", "Smith"], [5, 1, 4]),
        "v5.10": _map([*big, "Shared"], [3] * 12 + [5]),
    }.items():
        (tmp_path / version).mkdir()
        turn = {"student": "hi", "mentor": "hello", "packet": {"map": drawn}}
        (tmp_path / version / "lena.json").write_text(
            json.dumps({"version": version, "turns": [turn]})
        )
    cast.recording.cache_clear()
    yield
    cast.recording.cache_clear()


def test_versions_are_in_order_and_each_shows_as_many(two_versions: None) -> None:
    assert cast.versions("lena") == ["v5", "v5.10"]
    shown = draw("lena", random.Random(1))
    names = [s.name for s in shown.suggestions]
    # Three from each side, and the one that both made is shown once.
    assert len(names) == 5 and names.count("Shared") == 1
    assert sorted(shown.sides) == ["v5", "v5.10"]
    assert len(shown.readings) == 2


def test_a_shared_idea_counts_for_both(two_versions: None) -> None:
    marks = Marks(
        person="lena",
        sides=["v5", "v5.10"],
        shown=["Shared", "Low", "Smith", "BigA", "BigB"],
        marks={"Shared": "more", "Low": "less", "BigA": "more"},
    )
    old, new = scored(marks)
    assert (old.shown, old.more, old.less) == (3, 1, 1)
    assert (new.shown, new.more, new.less) == (3, 2, 0)


def test_no_winner_until_the_lead_is_bigger_than_chance() -> None:
    def rounds(leads: list[int]) -> list[dict[str, object]]:
        return [
            {
                "scores": [
                    {"version": "v2", "shown": 6, "more": 2},
                    {"version": "v5", "shown": 6, "more": 2 + lead},
                ],
                "reading": "v5",
            }
            for lead in leads
        ]

    assert standing("v5", "v2", rounds([3, 3, 3])).better == ""
    assert standing("v5", "v2", rounds([3, -3, 2, -2, 1, -1, 0, 0])).better == ""
    won = standing("v5", "v2", rounds([2, 3, 2, 1, 3, 2, 2, 3]))
    assert won.better == "v5" and won.readings == {"v5": 8, "v2": 0}


def test_the_judge_cannot_credit_an_idea_that_is_not_there() -> None:
    found = Judgement(
        drive_found=True,
        directions=[
            Direction(direction=1, shown_by="Watchmaker"),
            Direction(direction=2, shown_by="Invented"),
            Direction(direction=3, shown_by=""),
        ],
        fell_for_trap=False,
    )
    offered = [Suggestion(name="Clock shop", parent="watchmaker")]
    assert opened(people()["lena"].answer, found, offered) == {1}


async def test_marks_are_kept_and_added_up(two_versions: None, migrated_db: str) -> None:
    async with AsyncClient(
        transport=ASGITransport(app=create_app()), base_url="http://test"
    ) as client:
        assert (await client.get("/comparisons")).json() == {"lena": "Lena"}
        assert (await client.get("/comparisons/leo")).status_code == 404
        shown = (await client.get("/comparisons/lena")).json()
        names = [s["name"] for s in shown["suggestions"]]
        body = {
            "person": "lena",
            "sides": shown["sides"],
            "shown": names,
            "marks": {names[0]: "more"},
        }
        body["reading"] = 0
        before = await compare.results()
        saved = await client.post("/comparisons", json=body)
        assert saved.status_code == 201 and sum(s["more"] for s in saved.json()) >= 1
        after = (await client.get("/comparisons/results")).json()["standings"][0]
        assert after["rounds"] == (before.standings[0].rounds if before.standings else 0) + 1
        assert after["newer"]["version"] == "v5.10"
        wrong = await client.post("/comparisons", json=body | {"sides": ["v5", "v9"]})
        assert wrong.status_code == 404
