"""Decides what may enter the shared graph. Nothing is stored until it has passed here."""

from __future__ import annotations

from career_coach.agents.base import Agent
from career_coach.graph.models import GraphCheckInput, GraphCheckOutput
from career_coach.llm.factory import LLMFactory


class GraphChecker(Agent):
    """Keeps out the personal and the untrue, and spots one idea under two names."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``graph_checker`` model config."""
        super().__init__("graph_checker", factory)

    async def run(self, data: GraphCheckInput) -> GraphCheckOutput:
        """Rule on every idea and link. A failed call refuses them all."""
        result = await self.run_structured(
            system_template="graph_checker_system.j2",
            user_template="graph_checker_user.j2",
            context={"ideas": data.ideas, "links": data.links},
            output_model=GraphCheckOutput,
            fallback=GraphCheckOutput,
            log_input={"ideas": len(data.ideas), "links": len(data.links)},
        )
        return result.value
