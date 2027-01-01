"""Ways to run a turn over the same shared map (docs/atlas.md).

Each system answers in :meth:`System.reply`. What can wait until the person is reading
happens in :meth:`System.grow`, which returns more edits to the map.
"""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Collection

from career_coach.atlas.agents import (
    Advocate,
    Cartographer,
    Companion,
    Host,
    Listener,
    Lookout,
    Mapper,
    Scout,
    Sifter,
    Skeptic,
    Solo,
    Talker,
    Voice,
)
from career_coach.atlas.models import (
    AgentCall,
    Branch,
    CareerMap,
    MapEdits,
    Overview,
    Role,
    Step,
    Task,
    TurnResult,
    TurnView,
    Written,
)
from career_coach.llm.factory import LLMFactory
from career_coach.models.agent_io import Finding

LENSES = ("same_pull", "crossings", "own", "from_here", "nobody_told_you")
Calls = list[AgentCall]
LookUp = Callable[[list[str]], Awaitable[list[Finding]]]


class System(ABC):
    """Takes a view of the conversation, answers it, and grows the map."""

    def __init__(
        self, factory: LLMFactory, *, without: Collection[str] = (), look_up: LookUp | None = None
    ) -> None:
        """Set the system up.

        Args:
            factory: Builds the model clients.
            without: Agents or lenses to leave out, to see whether they earn their place.
            look_up: Runs web searches for facts. Without it the talker states none.
        """
        self._factory = factory
        self._without = frozenset(without)
        self._look_up = look_up

    @abstractmethod
    async def reply(self, view: TurnView, calls: Calls) -> Step:
        """Answer the person, with the edits made on the way."""

    @abstractmethod
    def _talker(self, calls: Calls) -> Talker:
        """The agent whose words reach the person."""

    async def mend(self, view: TurnView, step: Step, objections: list[str], calls: Calls) -> Step:
        """Write the reply once more, with what was wrong with it."""
        seen = view.model_copy(update={"map": view.map.apply_all(step.edits, view.said())})
        task = Task(
            view=seen, draft=step.reply, objections=objections, findings=step.findings or None
        )
        better = await self._talker(calls).run(task)
        return step.model_copy(update={"reply": better.reply or step.reply})

    async def grow(self, view: TurnView, before: CareerMap, step: Step, calls: Calls) -> Step:
        """Widen the map after the reply.

        Args:
            view: The view, with the reply's edits already on the map.
            before: The map before this message, to see whether anything was learned.
            step: The reply's step, with what the talker wants looked at.
            calls: Collects every model call.
        """
        return Step()

    async def turn(self, view: TurnView) -> TurnResult:
        """Both halves in one go, timed."""
        calls: Calls = []
        started = time.perf_counter()
        step = await self.reply(view, calls)
        reply_seconds = time.perf_counter() - started
        drawn = view.map.apply_all(step.edits, view.said())
        seen = view.model_copy(update={"map": drawn})
        more = await self.grow(seen, view.map, step, calls)
        return TurnResult(
            reply=step.reply,
            map=drawn.apply_all(more.edits, view.said()),
            calls=calls,
            reply_seconds=reply_seconds,
            total_seconds=time.perf_counter() - started,
            notes=[*step.notes, *more.notes],
            whisper=more.whisper,
        )

    async def _talk(self, agent: Talker, task: Task) -> tuple[Written, list[Finding]]:
        """One reply, with a look at the web first when the talker asks for it."""
        if self._look_up is None:
            return await agent.run(task), []
        task = task.model_copy(update={"can_search": True})
        out = await agent.run(task)
        if not out.search:
            return out, []
        found = await self._look_up(out.search[:3])
        again = await agent.run(task.model_copy(update={"findings": found}))
        edits = out.edits if again.edits == MapEdits() else again.edits
        return again.model_copy(update={"edits": edits}), found


class SoloSystem(System):
    """A: one mentor model reads, maps and talks in a single call."""

    def _talker(self, calls: Calls) -> Talker:
        return Solo(self._factory, calls)

    async def reply(self, view: TurnView, calls: Calls) -> Step:
        """Everything at once."""
        out, found = await self._talk(self._talker(calls), Task(view=view))
        return Step(reply=out.reply, edits=[out.edits], findings=found)


class TeamSystem(System):
    """B: listener, mapper and voice, with an advocate who can send each one back."""

    def _talker(self, calls: Calls) -> Talker:
        return Voice(self._factory, calls)

    async def reply(self, view: TurnView, calls: Calls) -> Step:
        """Listen, map, write, then defend all three and redo what does not hold."""
        edits, notes = await self._read_and_map(view, calls, {})
        drawn = view.map.apply_all(edits, view.said())
        voice = self._talker(calls)
        task = Task(
            view=view.model_copy(update={"map": drawn}),
            notes=notes,
            fresh=drawn.new_since(view.map),
        )
        first, found = await self._talk(voice, task)
        step = Step(reply=first.reply, edits=edits, findings=found)
        if "advocate" in self._without:
            return step
        review = await Advocate(self._factory, calls).run(
            task.model_copy(update={"draft": first.reply})
        )
        if not review.objections:
            return step

        sent: dict[Role, list[str]] = {}
        for o in review.objections:
            sent.setdefault(o.to, []).append(f"{o.problem} {o.instead}".strip())
        if "listener" in sent or "mapper" in sent:
            redone, notes = await self._read_and_map(
                view.model_copy(update={"map": drawn}), calls, sent, notes
            )
            edits = [*edits, *redone]
            drawn = drawn.apply_all(redone, view.said())
        again = Task(
            view=view.model_copy(update={"map": drawn}),
            notes=notes,
            draft=first.reply,
            objections=[text for texts in sent.values() for text in texts],
            fresh=drawn.new_since(view.map),
            findings=found or None,
        )
        better = await voice.run(again)
        return Step(
            reply=better.reply or first.reply,
            edits=edits,
            notes=[f"{o.to}: {o.problem}" for o in review.objections],
            findings=found,
        )

    async def _read_and_map(
        self,
        view: TurnView,
        calls: Calls,
        sent: dict[Role, list[str]],
        notes: str = "",
    ) -> tuple[list[MapEdits], str]:
        """Listener then mapper; after a review, only those who were sent back."""
        edits: list[MapEdits] = []
        if "listener" not in self._without and (not sent or "listener" in sent):
            task = Task(view=view, objections=sent.get("listener", []))
            heard = await Listener(self._factory, calls).run(task)
            edits.append(heard.edits)
            notes = heard.notes
        drawn: CareerMap = view.map.apply_all(edits, view.said())
        task = Task(
            view=view.model_copy(update={"map": drawn}),
            notes=notes,
            objections=sent.get("mapper", []),
        )
        proposed = await Mapper(self._factory, calls).run(task)
        edits.append(proposed.edits)
        return edits, "\n".join(n for n in (notes, proposed.notes) if n)


class ScoutSystem(System):
    """C: a companion answers at once; scouts widen the map while the person reads.

    Scouts look through different lenses and do not see each other's work, so they do
    not settle on the same few ideas. The sifter then compares everything they bring.
    """

    def _talker(self, calls: Calls) -> Talker:
        return Companion(self._factory, calls)

    async def reply(self, view: TurnView, calls: Calls) -> Step:
        """Answer now, and note what was heard."""
        out, found = await self._talk(self._talker(calls), Task(view=view))
        return Step(reply=out.reply, edits=[out.edits], findings=found, explore=out.explore)

    async def grow(self, view: TurnView, before: CareerMap, step: Step, calls: Calls) -> Step:
        """Send the scouts out, and sift what they bring back."""
        explore = step.explore
        learned = view.map.reasons != before.reasons or view.map.facts != before.facts
        if not learned and not explore:
            return Step()
        lenses = [lens for lens in LENSES if lens not in self._without]
        scout = Scout(self._factory, calls)
        found = await asyncio.gather(
            *(scout.run(Task(view=view, lens=x, notes=explore)) for x in lenses)
        )
        proposals: list[Branch] = [b for f in found for b in f.edits.branches]
        if "sifter" in self._without:
            return Step(edits=[MapEdits(branches=proposals)])
        sifted = await Sifter(self._factory, calls).run(
            Task(view=view, proposals=proposals, notes=explore)
        )
        return Step(edits=[sifted.edits], notes=sifted.cut)


class BackstageSystem(System):
    """D: what the first trial taught. One voice on stage, the team's argument behind it.

    The team argued well but made people wait and its replies swelled; the scouts kept
    replies quick but flooded the map. Here the mentor answers at once, and while the
    person reads, a mapper and a devil's advocate argue about the map. What the advocate
    thinks of the reply reaches the mentor before the next one.

    A lookout works beside the mentor. It sees the whole conversation from above: what the
    thing they named is an example of, and whether the talk has been in one corner. Being
    inside the newest message, the mentor misses both.
    """

    def _talker(self, calls: Calls) -> Talker:
        return Host(self._factory, calls)

    async def reply(self, view: TurnView, calls: Calls) -> Step:
        """Answer now, and say what is worth exploring."""
        task = Task(view=view)
        (out, found), overview = await asyncio.gather(
            self._talk(self._talker(calls), task), self._look_over(task, calls)
        )
        return Step(
            reply=out.reply,
            edits=[out.edits],
            findings=found,
            explore=out.explore,
            overview=overview,
        )

    async def _look_over(self, task: Task, calls: Calls) -> Overview | None:
        if "lookout" in self._without or not task.view.history:
            return None
        return await Lookout(self._factory, calls).run(task)

    async def grow(self, view: TurnView, before: CareerMap, step: Step, calls: Calls) -> Step:
        """Mapper proposes, advocate attacks, mapper settles it."""
        overview = step.overview
        if not step.explore.strip() and not (overview and overview.worth_exploring()):
            return Step()
        mapper = Cartographer(self._factory, calls)
        task = Task(view=view, notes=step.explore, overview=overview)
        first = await mapper.run(task)
        if "skeptic" in self._without:
            return Step(edits=[first.edits])
        task = task.model_copy(update={"proposals": first.edits.branches})
        review = await Skeptic(self._factory, calls).run(task)
        whisper = review.whisper
        if overview and overview.corner and overview.elsewhere:
            whisper = f"{whisper} {self._look_up_note(overview)}".strip()
        told = [f"{o.problem} {o.instead}".strip() for o in review.objections]
        settled = first
        if told:
            settled = await mapper.run(task.model_copy(update={"objections": told}))
            if settled.edits == MapEdits():
                settled = first
        return Step(edits=[settled.edits], notes=told, whisper=whisper)

    @staticmethod
    def _look_up_note(seen: Overview) -> str:
        return f"The talk has stayed in {seen.corner}. Look up from it next: {seen.elsewhere}"


SYSTEMS: dict[str, type[System]] = {
    "solo": SoloSystem,
    "team": TeamSystem,
    "scouts": ScoutSystem,
    "backstage": BackstageSystem,
}
