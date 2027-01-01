"""Three ways to run a turn over the same shared map (docs/atlas.md)."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import Collection

from career_coach.atlas.agents import (
    Advocate,
    Companion,
    Listener,
    Mapper,
    Scout,
    Sifter,
    Solo,
    Voice,
)
from career_coach.atlas.models import (
    AgentCall,
    Branch,
    CareerMap,
    MapEdits,
    Role,
    Task,
    TurnResult,
    TurnView,
)
from career_coach.llm.factory import LLMFactory

LENSES = ("same_pull", "crossings", "own", "from_here", "nobody_told_you")


class System(ABC):
    """Takes a view, returns a reply and the grown map."""

    def __init__(self, factory: LLMFactory, *, without: Collection[str] = ()) -> None:
        """``without`` leaves agents out, to see whether they earn their place."""
        self._factory = factory
        self._without = frozenset(without)

    async def turn(self, view: TurnView) -> TurnResult:
        """Run one turn and time it."""
        calls: list[AgentCall] = []
        started = time.perf_counter()
        result = await self._turn(view, calls, started)
        result.calls = calls
        result.total_seconds = time.perf_counter() - started
        result.reply_seconds = result.reply_seconds or result.total_seconds
        return result

    @abstractmethod
    async def _turn(self, view: TurnView, calls: list[AgentCall], started: float) -> TurnResult:
        """The system's own way of working."""


class SoloSystem(System):
    """A: one mentor model reads, maps and talks in a single call."""

    async def _turn(self, view: TurnView, calls: list[AgentCall], started: float) -> TurnResult:
        out = await Solo(self._factory, calls).run(Task(view=view))
        return TurnResult(reply=out.reply, map=view.map.apply(out.edits, view.said()))


class TeamSystem(System):
    """B: listener, mapper and voice, with an advocate who can send each one back."""

    async def _turn(self, view: TurnView, calls: list[AgentCall], started: float) -> TurnResult:
        drawn, notes = await self._read_and_map(view, calls, {})
        voice = Voice(self._factory, calls)
        task = Task(view=view.model_copy(update={"map": drawn}), notes=notes)
        task.fresh = drawn.new_since(view.map)
        reply = (await voice.run(task)).reply
        if "advocate" in self._without:
            return TurnResult(reply=reply, map=drawn)

        review = await Advocate(self._factory, calls).run(task.model_copy(update={"draft": reply}))
        if not review.objections:
            return TurnResult(reply=reply, map=drawn)
        sent: dict[Role, list[str]] = {}
        for o in review.objections:
            sent.setdefault(o.to, []).append(f"{o.problem} {o.instead}".strip())
        if "listener" in sent or "mapper" in sent:
            drawn, notes = await self._read_and_map(
                view.model_copy(update={"map": drawn}), calls, sent, notes
            )
        again = Task(
            view=view.model_copy(update={"map": drawn}),
            notes=notes,
            draft=reply,
            objections=[text for texts in sent.values() for text in texts],
            fresh=drawn.new_since(view.map),
        )
        better = (await voice.run(again)).reply
        return TurnResult(
            reply=better or reply,
            map=drawn,
            notes=[f"{o.to}: {o.problem}" for o in review.objections],
        )

    async def _read_and_map(
        self,
        view: TurnView,
        calls: list[AgentCall],
        sent: dict[Role, list[str]],
        notes: str = "",
    ) -> tuple[CareerMap, str]:
        """Listener then mapper; after a review, only those who were sent back."""
        drawn = view.map
        if "listener" not in self._without and (not sent or "listener" in sent):
            task = Task(view=view, objections=sent.get("listener", []))
            heard = await Listener(self._factory, calls).run(task)
            drawn = drawn.apply(heard.edits, view.said())
            notes = heard.notes
        task = Task(
            view=view.model_copy(update={"map": drawn}),
            notes=notes,
            objections=sent.get("mapper", []),
        )
        proposed = await Mapper(self._factory, calls).run(task)
        drawn = drawn.apply(proposed.edits, view.said())
        return drawn, "\n".join(n for n in (notes, proposed.notes) if n)


class ScoutSystem(System):
    """C: a companion answers at once; scouts widen the map while the person reads.

    Scouts look through different lenses and do not see each other's work, so they do
    not settle on the same few ideas. The sifter then compares everything they bring.
    """

    async def _turn(self, view: TurnView, calls: list[AgentCall], started: float) -> TurnResult:
        out = await Companion(self._factory, calls).run(Task(view=view))
        reply_seconds = time.perf_counter() - started
        drawn = view.map.apply(out.edits, view.said())
        result = TurnResult(reply=out.reply, map=drawn, reply_seconds=reply_seconds)
        if drawn.reasons == view.map.reasons and drawn.facts == view.map.facts:
            return result  # nothing new was learned, so there is nowhere new to look

        seen = view.model_copy(update={"map": drawn})
        lenses = [lens for lens in LENSES if lens not in self._without]
        scout = Scout(self._factory, calls)
        found = await asyncio.gather(*(scout.run(Task(view=seen, lens=x)) for x in lenses))
        proposals: list[Branch] = [b for f in found for b in f.edits.branches]
        if "sifter" in self._without:
            result.map = drawn.apply(MapEdits(branches=proposals), view.said())
            return result
        sifted = await Sifter(self._factory, calls).run(Task(view=seen, proposals=proposals))
        result.map = drawn.apply(sifted.edits, view.said())
        result.notes = sifted.cut
        return result


SYSTEMS: dict[str, type[System]] = {"solo": SoloSystem, "team": TeamSystem, "scouts": ScoutSystem}
