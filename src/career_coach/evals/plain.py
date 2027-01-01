"""A plain chat with a strong model: the bar the product has to clear.

It gets no product prompt, memory or search, only the conversation. Offline
evaluation only; nothing is saved.
"""

from __future__ import annotations

from uuid import UUID, uuid4

from career_coach.agents.base import Agent
from career_coach.llm.client import Message
from career_coach.llm.factory import LLMFactory
from career_coach.pipeline.progress import ProgressSink
from career_coach.pipeline.turn import TurnResult


class PlainChatPipeline(Agent):
    """Looks like a turn pipeline, so the same students can talk to it."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``plain_chat`` model config and start an empty chat."""
        super().__init__("plain_chat", factory)
        self._messages = [Message(role="system", content=self.render_prompt("plain_chat.j2"))]
        self._session_id = uuid4()

    async def process_turn(
        self,
        user_id: UUID,
        user_message: str,
        session_id: UUID | None = None,
        on_progress: ProgressSink | None = None,
    ) -> TurnResult:
        """Answer one message with the whole chat as context."""
        self._messages.append(Message(role="user", content=user_message))
        t0 = self.now_ms()
        response = await self.complete(self._messages)
        self._messages.append(Message(role="assistant", content=response.text))
        await self.log_call(
            turn_id=None,
            user_id=user_id,
            input_payload={},
            output_payload={"text": response.text},
            latency_ms=self.now_ms() - t0,
            tokens_in=response.tokens_in,
            tokens_out=response.tokens_out,
        )
        return TurnResult(response=response.text, turn_id=None, session_id=self._session_id)

    async def drain_background(self) -> None:
        """Nothing runs after the reply."""
