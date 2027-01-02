"""The agents the systems are built from. All read the same view and share one map."""

from __future__ import annotations

from typing import TypeVar

from pydantic import BaseModel

from career_coach.agents.base import Agent
from career_coach.atlas.models import (
    AgentCall,
    Charted,
    Heard,
    Judged,
    Offered,
    Overview,
    Proposed,
    Review,
    Sifted,
    Sprouted,
    Task,
    Written,
)
from career_coach.kb.career_map import sample_career_map
from career_coach.llm.factory import LLMFactory

OutT = TypeVar("OutT", bound=BaseModel)


class AtlasAgent(Agent):
    """Renders ``atlas_<name>.j2`` with the shared view and records each call."""

    uses_kb = False
    partial = False  # keep the finished items of an answer that was cut off

    def __init__(self, factory: LLMFactory, calls: list[AgentCall]) -> None:
        """Bind to the ``atlas_<role>`` model config and the turn's call list."""
        super().__init__(f"atlas_{type(self).__name__.lower()}", factory)
        self._calls = calls

    def _nothing(self, output: type[OutT]) -> OutT:
        """What is left when a call fails twice: no edits, and a plain sorry if it talks."""
        if "reply" in output.model_fields:
            return output(reply=self.render_prompt("mentor_fallback.j2").strip())
        return output()

    async def _ask(self, task: Task, output: type[OutT]) -> OutT:
        started = self.now_ms()
        result = await self.run_structured(
            system_template=f"{self.name}.j2",
            user_template="atlas_view.j2",
            context={"t": task, "routes": sample_career_map() if self.uses_kb else {}},
            output_model=output,
            fallback=lambda: self._nothing(output),
            partial=self.partial,
        )
        self._calls.append(
            AgentCall(
                agent=self.name.removeprefix("atlas_"),
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                seconds=(self.now_ms() - started) / 1000,
                failed=result.fallback_reason is not None,
            )
        )
        return result.value


class Talker(AtlasAgent):
    """Writes what the person reads."""

    async def run(self, task: Task) -> Written:
        """Write the reply, with map edits if this agent also reads and maps."""
        return await self._ask(task, Written)


class Listener(AtlasAgent):
    """Works out what in a message matters, and the reason behind it."""

    async def run(self, task: Task) -> Heard:
        """Read the newest message against everything before it."""
        return await self._ask(task, Heard)


class Mapper(AtlasAgent):
    """Looks over the whole map and predicts the next branches."""

    uses_kb = True

    async def run(self, task: Task) -> Proposed:
        """Propose branches, and correct ones that no longer hold."""
        return await self._ask(task, Proposed)


class Voice(Talker):
    """The only one the person hears, in the team."""


class Advocate(AtlasAgent):
    """Argues against the reading, the branches and the reply."""

    async def run(self, task: Task) -> Review:
        """Object to what does not hold up."""
        return await self._ask(task, Review)


class Solo(Talker):
    """One mind that listens, maps and talks."""

    uses_kb = True


class Companion(Talker):
    """Listens and talks, and leaves exploring to the scouts."""


class Scout(AtlasAgent):
    """Explores one corner of the world of work, widely."""

    uses_kb = True

    async def run(self, task: Task) -> Proposed:
        """Bring back whatever is worth a look through this lens."""
        return await self._ask(task, Proposed)


class Sifter(AtlasAgent):
    """Cuts what the scouts should not have brought, and places the rest."""

    async def run(self, task: Task) -> Sifted:
        """Decide what goes on the map."""
        return await self._ask(task, Sifted)


class Host(Talker):
    """On stage: listens and talks at once, and says what is worth exploring."""


class Cartographer(AtlasAgent):
    """Backstage: overviews the map and predicts the next branches."""

    uses_kb = True
    partial = True

    async def run(self, task: Task) -> Charted:
        """Think of worlds first, then of the work in them."""
        return await self._ask(task, Charted)


class Skeptic(AtlasAgent):
    """Backstage: the devil's advocate against the branches, the reading and the reply."""

    async def run(self, task: Task) -> Judged:
        """Judge each proposal, name what is missing, and leave the mentor a note."""
        return await self._ask(task, Judged)


class Lookout(AtlasAgent):
    """Beside the mentor: what their example stands for, and whether to look up from it."""

    async def run(self, task: Task) -> Overview:
        """See the conversation from above."""
        return await self._ask(task, Overview)


class Brancher(AtlasAgent):
    """Grows open branches from one blob, when they double-click it."""

    uses_kb = True
    partial = True

    async def run(self, task: Task) -> Sprouted:
        """What lies next to the blob, as near or as far as they asked."""
        return await self._ask(task, Sprouted)


class Asker(AtlasAgent):
    """Offers things that could be true of them, so they can tell more without typing."""

    async def run(self, task: Task) -> Offered:
        """What we would like to know next, as statements they can say yes or no to."""
        return await self._ask(task, Offered)
