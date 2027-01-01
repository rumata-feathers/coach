"""The two LLM roles of the evaluation: a simulated student and a judge.

Both are ordinary :class:`Agent` modules, so their models come from
``config/models.yaml`` and their prompts from ``config/prompts/``. The judge
uses a different model family from the coach, so the coach's model does not
grade its own writing.
"""

from __future__ import annotations

from uuid import UUID

from career_coach.agents.base import Agent
from career_coach.evals.models import JudgeInput, Judgement, StudentInput, StudentMessage
from career_coach.llm.factory import LLMFactory


class EvalAgentError(RuntimeError):
    """The student or judge gave no usable output, so the run has no score."""


class SimulatedStudent(Agent):
    """Plays a persona and replies to the coach in character."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``sim_student`` model config."""
        super().__init__("sim_student", factory)

    async def run(self, data: StudentInput, *, user_id: UUID | None = None) -> StudentMessage:
        """Write the student's next message."""
        result = await self.run_structured(
            system_template="sim_student_system.j2",
            user_template="sim_student_user.j2",
            context={"p": data.persona, "exchanges": data.exchanges},
            output_model=StudentMessage,
            fallback=lambda: StudentMessage(message="-"),
            user_id=user_id,
        )
        if result.fallback_reason is not None:
            raise EvalAgentError("simulated student produced no message")
        return result.value


class ConversationJudge(Agent):
    """Scores a finished conversation against the persona's hidden truth."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``sim_judge`` model config."""
        super().__init__("sim_judge", factory)

    async def run(self, data: JudgeInput, *, user_id: UUID | None = None) -> Judgement:
        """Return scores. Raises rather than inventing a neutral score."""
        result = await self.run_structured(
            system_template="sim_judge_system.j2",
            user_template="sim_judge_user.j2",
            context={"p": data.persona, "exchanges": data.exchanges},
            output_model=Judgement,
            fallback=lambda: Judgement(
                understanding=1,
                usefulness=1,
                specificity=1,
                question_quality=1,
                honesty=1,
                voice=1,
                worst_moment="",
                most_important_fix="",
            ),
            user_id=user_id,
        )
        if result.fallback_reason is not None:
            raise EvalAgentError("judge produced no scores")
        return result.value
