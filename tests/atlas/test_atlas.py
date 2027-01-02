"""The atlas: the map never loses anything, and each system hands work on as drawn."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from career_coach.atlas.models import (
    Branch,
    CareerMap,
    Exchange,
    Judged,
    MapEdits,
    Offer,
    Reason,
    TurnView,
)
from career_coach.atlas.systems import (
    LENSES,
    BackstageSystem,
    ScoutSystem,
    SoloSystem,
    System,
    TeamSystem,
)
from career_coach.atlas.trial import AtlasJudge, converse, judge_blind, load_cases
from career_coach.llm.factory import LLMFactory
from career_coach.llm.mock import MockLLMClient

_ROOT = Path(__file__).resolve().parents[2]
_SAID = "I love the rush of Friday nights. Not chef work though."


def _branch(name: str = "Live events", **kw: Any) -> dict[str, Any]:
    return {"name": name, "kind": "job", "fit": 5, "why": "It all happens live.", **kw}


def _reason(**kw: Any) -> dict[str, Any]:
    quotes = ["the rush of friday nights"]
    return {"name": "Live pressure", "standing": "said", "quotes": quotes, **kw}


def test_words_they_never_said_are_dropped() -> None:
    edits = MapEdits(
        reasons=[
            Reason(**_reason()),
            Reason(name="Fame", standing="said", quotes=["make me famous"]),
        ]
    )
    drawn = CareerMap().apply(edits, _SAID)
    assert drawn.reasons["live-pressure"].standing == "said"
    assert drawn.reasons["fame"].standing == "hunch"
    assert drawn.reasons["fame"].quotes == []


def test_only_their_own_words_turn_a_branch_down_and_it_stays() -> None:
    drawn = CareerMap().apply(
        MapEdits(branches=[Branch(**_branch(liked_with="I love the rush"))]), _SAID
    )
    drawn = drawn.apply(MapEdits(branches=[Branch(**_branch(fit=1, why=""))]), _SAID)
    assert drawn.branches["live-events"].fit == 5
    assert drawn.branches["live-events"].why == "It all happens live."
    drawn = drawn.apply(MapEdits(branches=[Branch(**_branch(refused_with="Not chef work"))]), _SAID)
    assert drawn.branches["live-events"].fit == 1


async def test_solo_does_it_in_one_call(llm: tuple[LLMFactory, MockLLMClient]) -> None:
    factory, client = llm
    client.queue(json.dumps({"edits": {"branches": [_branch()]}, "reply": "Fridays, then."}))
    result = await SoloSystem(factory).turn(TurnView(message=_SAID))
    assert result.reply == "Fridays, then."
    assert list(result.map.branches) == ["live-events"]
    assert len(client.calls) == 1


async def test_advocate_sends_only_the_right_agent_back(
    llm: tuple[LLMFactory, MockLLMClient],
) -> None:
    factory, client = llm
    objection = {"to": "mapper", "problem": "Too obvious.", "instead": "Try control rooms."}
    client.queue(
        json.dumps({"edits": {"reasons": [_reason()]}, "notes": "They love the rush."}),
        json.dumps({"edits": {"branches": [_branch("Chef")]}}),
        json.dumps({"reply": "first"}),
        json.dumps({"objections": [objection]}),
        json.dumps({"edits": {"branches": [_branch("Control room")]}}),
        json.dumps({"reply": "second"}),
    )
    result = await TeamSystem(factory).turn(TurnView(message=_SAID))
    agents = ["listener", "mapper", "voice", "advocate", "mapper", "voice"]
    assert [c.agent for c in result.calls] == agents
    assert result.reply == "second"
    assert {"chef", "control-room"} == set(result.map.branches)
    assert "Try control rooms." in client.calls[4].messages[1].content
    assert "first" in client.calls[5].messages[1].content


async def test_team_works_without_any_one_agent(llm: tuple[LLMFactory, MockLLMClient]) -> None:
    factory, client = llm
    client.queue(json.dumps({}), json.dumps({"reply": "ok"}))
    result = await TeamSystem(factory, without=["listener", "advocate"]).turn(
        TurnView(message=_SAID)
    )
    assert [c.agent for c in result.calls] == ["mapper", "voice"]


async def test_scouts_look_only_when_something_new_was_learned(
    llm: tuple[LLMFactory, MockLLMClient],
) -> None:
    factory, client = llm
    found = json.dumps({"edits": {"branches": [_branch()]}})
    client.queue(
        json.dumps({"edits": {"reasons": [_reason()]}, "reply": "hm"}), *[found] * (len(LENSES) + 1)
    )
    result = await ScoutSystem(factory).turn(TurnView(message=_SAID))
    assert [c.agent for c in result.calls] == ["companion", *["scout"] * len(LENSES), "sifter"]
    assert result.reply_seconds <= result.total_seconds
    client.queue(json.dumps({"reply": "sure"}))
    again = await ScoutSystem(factory).turn(TurnView(message="ok thanks", map=result.map))
    assert len(again.calls) == 1


async def test_judge_never_sees_names(llm: tuple[LLMFactory, MockLLMClient]) -> None:
    factory, client = llm
    case = load_cases(_ROOT / "evals" / "atlas_cases.yaml")[0]
    client.default_response = json.dumps({"reply": "hm"})
    systems: dict[str, type[System]] = {"solo": SoloSystem, "scouts": ScoutSystem}
    runs = [await converse(name, kind(factory), case) for name, kind in systems.items()]
    marks = {"reasons": 5, "branches": 5, "keeps": 5, "holds": 5, "talk": 5}
    client.queue(
        json.dumps({"systems": [{"label": x, **marks} for x in "PQ"], "best_first": ["Q", "P"]})
    )
    verdict = await judge_blind(AtlasJudge(factory), case, runs, random.Random(1))
    assert set(verdict.best_first) == set(systems)
    seen = client.calls[-1].messages[1].content
    assert "MENTOR P" in seen and "scouts" not in seen


async def test_an_answer_lost_to_reasoning_is_asked_again_without_it(
    llm: tuple[LLMFactory, MockLLMClient],
) -> None:
    factory, client = llm
    client.queue("", json.dumps({"reply": "Here now."}))
    result = await SoloSystem(factory).turn(TurnView(message=_SAID))
    assert result.reply == "Here now."
    assert [c.extra_body for c in client.calls] == [
        {"reasoning_effort": "low"},
        {"reasoning_effort": "none"},
    ]


def test_two_names_for_one_thing_become_one_without_losing_their_words() -> None:
    drawn = CareerMap().apply(
        MapEdits(
            reasons=[
                Reason(**_reason()),
                Reason(name="The rush", standing="said", quotes=["I love the rush"]),
            ],
            branches=[
                Branch(**_branch(because=["The rush"], liked_with="I love the rush")),
                Branch(**_branch("Stage crew", parent="Live events")),
            ],
        ),
        _SAID,
    )
    drawn = drawn.apply(
        MapEdits(
            reasons=[Reason(name="Live pressure", standing="said", merges=["The rush"])],
            branches=[Branch(**_branch("Running live shows", merges=["Live events"]))],
        ),
        _SAID,
    )
    assert list(drawn.reasons) == ["live-pressure"]
    assert len(drawn.reasons["live-pressure"].quotes) == 2
    assert set(drawn.branches) == {"running-live-shows", "stage-crew"}
    assert drawn.branches["running-live-shows"].because == ["Live pressure"]
    assert drawn.branches["running-live-shows"].liked_with == "I love the rush"
    assert drawn.branches["stage-crew"].parent == "Running live shows"


async def test_the_advocate_judges_fit_and_keeps_out_only_repeats_and_the_hopeless(
    llm: tuple[LLMFactory, MockLLMClient],
) -> None:
    factory, client = llm
    verdicts = [
        {"name": "Chef", "fit": 2, "doubt": "You said not chef work."},
        {"name": "Kitchen chef", "fit": 1, "same_as": "Chef"},
        {"name": "Ports", "fit": None, "same_as": "Ports"},
        {"name": "Canteen", "fit": 0},
    ]
    missing = [_branch("Control room", fit=4), _branch("Chef", fit=5)]
    client.queue(
        json.dumps({"edits": {"reasons": [_reason()]}, "explore": "the rush", "reply": "Hm."}),
        json.dumps(
            {
                "edits": {
                    "branches": [_branch(n) for n in ("Chef", "Kitchen chef", "Ports", "Canteen")]
                }
            }
        ),
        json.dumps({"verdicts": verdicts, "missing": missing, "whisper": "They hate Mondays."}),
    )
    system = BackstageSystem(factory)
    result = await system.turn(TurnView(message=_SAID))
    assert [c.agent for c in result.calls] == ["host", "cartographer", "skeptic"]
    fits = {key: b.fit for key, b in result.map.branches.items()}
    assert fits == {"chef": 2, "ports": 5, "control-room": 4}
    assert result.map.branches["chef"].doubt == "You said not chef work."
    assert result.whisper == "They hate Mondays."

    client.queue(json.dumps({"reply": "Sure."}))
    later = TurnView(message="ok", map=result.map, whisper=result.whisper)
    assert len((await system.turn(later)).calls) == 1
    assert "They hate Mondays." in client.calls[3].messages[1].content


async def test_the_lookout_widens_the_map_when_the_mentor_did_not_ask(
    llm: tuple[LLMFactory, MockLLMClient],
) -> None:
    factory, client = llm
    seen = {
        "clues": [{"said": "an old ferry", "kind": "Running old machines", "others": ["Mills"]}],
        "corner": "beehive sensors",
        "elsewhere": "being the one who notices first",
        "passed": "which part they dreaded",
    }
    client.queue(
        json.dumps({"reply": "Nice."}),
        json.dumps(seen),
        json.dumps({"edits": {"branches": [_branch("Running old machines", kind="area")]}}),
        json.dumps({"verdicts": []}),
    )
    view = TurnView(message="an old ferry", history=[Exchange(student="hives", mentor="ok")])
    result = await BackstageSystem(factory).turn(view)
    assert [c.agent for c in result.calls] == ["host", "lookout", "cartographer", "skeptic"]
    told = client.calls[2].messages[1].content
    assert '"an old ferry" stands for: Running old machines. Others of that kind: Mills' in told
    assert "being the one who notices first" in result.whisper
    assert "closed: which part they dreaded" in result.whisper


def test_a_tapped_button_is_not_something_they_said() -> None:
    history = [Exchange(student="Show me more in Live events.", mentor="ok")]
    view = TurnView(message="I love live events", history=history)
    assert view.said() == "I love live events"
    branch = Branch(**_branch(liked_with="Show me more in Live events.", why="Pays [3]."))
    drawn = CareerMap().apply(MapEdits(branches=[branch]), view.said())
    assert drawn.branches["live-events"].liked_with == ""
    assert drawn.branches["live-events"].why == "Pays."


def test_a_map_saved_before_v5_still_opens() -> None:
    old = {n: {"name": n, "fit": n} for n in ("strong", "possible", "unsure", "poor")}
    drawn = CareerMap.model_validate({"branches": old})
    assert [b.fit for b in drawn.branches.values()] == [5, 3, None, 1]


def test_branches_grown_at_a_tap_hang_from_the_blob_and_change_nothing_else() -> None:
    drawn = CareerMap().apply(MapEdits(branches=[Branch(**_branch())]), "")
    new = [Branch(**_branch(why="other")), Branch(name="Rigging", parent="Elsewhere")]
    grown = drawn.grown_from("b:live-events", new)
    assert grown.branches["live-events"] == drawn.branches["live-events"]
    assert grown.branches["rigging"].parent == drawn.branches["live-events"].name
    assert grown.branches["rigging"].fit is None


def test_answers_by_tap_become_what_we_know() -> None:
    offers = [Offer(name=n, reading=f"You {n}.", side=s) for n, s in (("a", "push"), ("b", "fact"))]
    drawn = CareerMap().offering([*offers, Offer(name="c")], "r:x")
    drawn = drawn.answered("o:a", True).answered("o:b", True).answered("o:c", False)
    assert drawn.reasons["a"].standing == "said" and not drawn.reasons["a"].pulls
    assert drawn.facts == ["You b."]
    assert list(drawn.offers) == ["c"] and drawn.offers["c"].refused
    assert drawn.offering([Offer(name="C"), Offer(name="A")], "h:pull") == drawn
    again = drawn.apply(MapEdits(reasons=[Reason(name="a", standing="hunch", pulls=False)]), "")
    assert again.reasons["a"].standing == "said"


async def test_the_mentor_sees_what_is_selected(llm: tuple[LLMFactory, MockLLMClient]) -> None:
    factory, client = llm
    client.queue(json.dumps({"reply": "Yes."}))
    await BackstageSystem(factory).turn(TurnView(message="what is this?", about="Live events"))
    assert '"Live events" selected' in str(client.calls[0])


def test_two_wordings_of_one_thing_are_one_branch() -> None:
    known = CareerMap().apply(MapEdits(branches=[Branch(name="Clinical trials statistics")]), "")
    new = [
        Branch(name=n) for n in ("Clinical trial statistician", "Trial design", "Your trial design")
    ]
    settled = Judged().settle(MapEdits(branches=new), known)
    assert [b.name for b in settled.branches] == ["Trial design"]


def _rated_map() -> CareerMap:
    reasons = [_reason(name=n) | {"quotes": ["loud"]} for n in ("One", "Two", "Three")]
    branches = [
        _branch("Stage rigger", parent="Live events", because=["One", "Two", "Three"], fit=4),
        _branch("Sound crew", parent="Live events", because=["One", "Two"], fit=4),
        _branch("Tax office", because=["One"], fit=4),
        _branch("Unknown", because=[], fit=None),
    ]
    edits = MapEdits.model_validate({"reasons": reasons, "branches": branches})
    return CareerMap().apply(edits, "loud")


def test_work_that_serves_more_of_their_reasons_scores_higher() -> None:
    assert _rated_map().scores == {"stage-rigger": 4.5, "sound-crew": 4.0, "tax-office": 3.5}


def test_a_tap_moves_the_branch_and_what_is_like_it_and_can_be_taken_back() -> None:
    before = _rated_map()
    drawn = before.liked("b:sound-crew", "less")
    assert drawn.scores["sound-crew"] == 1
    moved = {k: before.scores[k] - drawn.scores[k] for k in ("stage-rigger", "tax-office")}
    assert moved["stage-rigger"] > moved["tax-office"] > 0
    more = drawn.liked("b:sound-crew", "more")
    assert more.scores["sound-crew"] == 5 and more.branches["sound-crew"].guess == 4
    assert more.scores["stage-rigger"] > before.scores["stage-rigger"]
    assert more.liked("b:sound-crew", None) == before
    assert before.liked("b:gone", "more") == before


def test_no_agent_can_make_or_undo_a_tap() -> None:
    drawn = _rated_map().liked("b:sound-crew", "less")
    renamed = _branch("Concert sound", fit=5, liking="more", merges=["Sound crew"])
    fresh = _branch("Roadie", fit=3, liking="more")
    after = drawn.apply(MapEdits.model_validate({"branches": [renamed, fresh]}), "")
    assert after.branches["concert-sound"].liking == "less"
    assert after.scores["concert-sound"] == 1
    assert after.branches["roadie"].liking is None


async def test_agents_see_the_taps(llm: tuple[LLMFactory, MockLLMClient]) -> None:
    factory, mock = llm
    mock.queue(json.dumps({"reply": "Ok."}))
    view = TurnView(message="More?", map=_rated_map().liked("b:sound-crew", "less"))
    await BackstageSystem(factory).turn(view)
    assert "They tapped: less like this." in str(mock.calls[0])
