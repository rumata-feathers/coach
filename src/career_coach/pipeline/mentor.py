"""The mentor's turn: one writer, search only for facts, checks by risk.

Runs beside :class:`~career_coach.pipeline.turn.TurnPipeline` while the owner
compares them (docs/mentor.md). Same inputs, same :class:`TurnResult`.

    load portrait -> Mentor -> [search -> Mentor] -> Supervisor + Reader + [Critic] -> save

The portrait lives in ``turns.intent_packet``, so no table changes.
"""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from career_coach.agents.added_reader import AddedReader
from career_coach.agents.critic import Critic
from career_coach.agents.mentor import Mentor
from career_coach.agents.reader import Reader
from career_coach.agents.supervisor import Supervisor
from career_coach.config import get_settings
from career_coach.llm.factory import LLMFactory
from career_coach.memory.episodic import EpisodicRepo, Session
from career_coach.models.agent_io import (
    Citation,
    CoachOutput,
    CriticInput,
    CriticVerdict,
    Finding,
    SupervisorInput,
)
from career_coach.models.intent import IntentPacket
from career_coach.models.mentor import (
    AddedNotes,
    MentorInput,
    MentorOutput,
    Portrait,
    ReaderInput,
    ReaderVerdict,
)
from career_coach.pipeline.progress import ProgressSink, emit, reset_sink, set_sink
from career_coach.pipeline.turn import TurnResult
from career_coach.web.client import WebSearchClient
from career_coach.web.factory import get_client
from career_coach.web.links import gone
from career_coach.web.sources import trust_rank

logger = logging.getLogger("career_coach.pipeline.mentor")

FLOW = "mentor"
_RESULTS_PER_QUERY = 5
_SNIPPET_CHARS = 1200
_MAX_FINDINGS = 9
_SAFETY_CHARS = 6000


class MentorPipeline:
    """Stateless service that answers one message as the mentor."""

    def __init__(self, factory: LLMFactory, *, web: WebSearchClient | None = None) -> None:
        """Build the agents. ``web`` defaults to the configured search client."""
        self._mentor = Mentor(factory)
        self._critic = Critic(factory)
        self._supervisor = Supervisor(factory)
        self._reader = Reader(factory)
        self._added = AddedReader(factory)
        self._episodic = EpisodicRepo()
        self._web = web

    async def process_turn(
        self,
        user_id: UUID,
        user_message: str,
        session_id: UUID | None = None,
        on_progress: ProgressSink | None = None,
    ) -> TurnResult:
        """Answer one message and save the turn."""
        token = set_sink(on_progress)
        try:
            return await self._process(user_id, user_message, session_id)
        finally:
            reset_sink(token)

    async def read_added(self, text: str, user_id: UUID) -> AddedNotes | None:
        """Notes from a document they added; None when it could not be read just now."""
        return await self._added.run(text, user_id=user_id)

    async def process_added(
        self,
        user_id: UUID,
        added: AddedNotes,
        text: str,
        session_id: UUID | None = None,
        on_progress: ProgressSink | None = None,
    ) -> TurnResult:
        """Answer a document they added. ``text`` is only checked for danger, not kept."""
        token = set_sink(on_progress)
        try:
            return await self._process(
                user_id, self._added.message(added), session_id, added=added, safety_text=text
            )
        finally:
            reset_sink(token)

    async def drain_background(self) -> None:
        """Nothing runs after the reply; present so both pipelines look the same."""

    async def _process(
        self,
        user_id: UUID,
        message: str,
        session_id: UUID | None,
        *,
        added: AddedNotes | None = None,
        safety_text: str = "",
    ) -> TurnResult:
        emit("understander")
        session, saved = await asyncio.gather(
            self._session(user_id, session_id), self._episodic.latest_portrait(user_id, FLOW)
        )
        portrait = Portrait.model_validate(saved or {})
        notes = added.notes if added else []
        if notes:
            known = [n for n in portrait.added if n not in notes]
            portrait = Portrait.model_validate(portrait.model_dump() | {"added": [*known, *notes]})
        data = MentorInput(
            user_message=message,
            portrait=portrait,
            just_added=notes,
            recent_turns=await self._episodic.get_recent(session.session_id, limit=20),
        )
        drafts: list[MentorOutput] = []
        data, out = await self._answer(data, drafts, user_id)

        emit("critic" if data.findings is not None else "supervisor")
        event, verdict, read = await asyncio.gather(
            self._supervisor.run(
                SupervisorInput(
                    user_message=f"{message}\n{safety_text[:_SAFETY_CHARS]}".strip(),
                    response_text=out.response_text,
                    specific_ask=message,
                    flow_used=FLOW,
                ),
                user_id=user_id,
            ),
            self._criticise(data, out, user_id),
            self._read(data, out, user_id),
        )
        complaints = [self._reader.feedback(read, out.portrait.missing())]
        if verdict is not None and verdict.verdict != "pass":
            complaints += [*verdict.specific_complaints, verdict.suggested_fix or ""]
        feedback = "\n".join(c for c in complaints if c)
        if feedback:
            again = data.model_copy(update={"feedback": feedback})
            data, out = await self._answer(again, drafts, user_id)

        text = out.response_text
        blocked = event.action == "block" and event.scripted_override
        if blocked:
            text = event.scripted_override or text
        turn_id = await self._episodic.save_turn(
            session_id=session.session_id,
            user_id=user_id,
            user_message=message,
            assistant_message=text,
            intent_packet={
                "portrait": out.portrait.model_dump(),
                "kind": out.kind,
                "checks": out.failures,
                "question": out.question.model_dump() if out.question else None,
                "removed": out.removed,
                "reader": read.model_dump(),
            },
            flow_used=FLOW,
            critic_verdicts=[verdict.model_dump()] if verdict else None,
            tokens_used={
                "input": sum(d.tokens_in for d in drafts),
                "output": sum(d.tokens_out for d in drafts),
            },
            deployment_version=get_settings().deployment_version,
        )
        return TurnResult(
            response=text,
            turn_id=turn_id,
            session_id=session.session_id,
            citations=[] if blocked else [c.model_dump(mode="json") for c in out.citations],
            portrait=out.portrait.model_dump(),
        )

    async def _answer(
        self, data: MentorInput, drafts: list[MentorOutput], user_id: UUID
    ) -> tuple[MentorInput, MentorOutput]:
        """Write a reply, looking facts up first when the mentor asks to."""
        emit("coach")
        out = await self._mentor.run(data, user_id=user_id)
        drafts.append(out)
        if out.search:
            emit("researcher", {"queries": out.search})
            found = await self._look_up(out.search)
            data = data.model_copy(update={"findings": found, "portrait": out.portrait})
            emit("coach")
            out = await self._mentor.run(data, user_id=user_id)
            drafts.append(out)
        return data, out

    async def _session(self, user_id: UUID, session_id: UUID | None) -> Session:
        """The person's own session, or a new one."""
        if session_id is not None:
            session = await self._episodic.get_session(session_id)
            if session is not None and session.user_id == user_id:
                return session
        return await self._episodic.create_session(user_id)

    async def _look_up(self, queries: list[str]) -> list[Finding]:
        """Search every query at once; a failed search is an empty one."""
        if self._web is None:
            self._web = get_client("researcher")
        results = await asyncio.gather(
            *(self._web.search(q, max_results=_RESULTS_PER_QUERY) for q in queries),
            return_exceptions=True,
        )
        findings: dict[str, Finding] = {}
        for result in results:
            if isinstance(result, BaseException):
                logger.warning("Search failed; answering without it: %r", result)
                continue
            for page in result:
                findings.setdefault(
                    page.url,
                    Finding(
                        claim=f"{page.title}: {(page.content or page.snippet)[:_SNIPPET_CHARS]}",
                        confidence=0.6,
                        citations=[Citation(url=page.url, title=page.title)],
                    ),
                )
        dead = await gone(list(findings))
        alive = [f for url, f in findings.items() if url not in dead]
        ranked = sorted(alive, key=lambda f: trust_rank(f.citations[0].url or ""))
        return ranked[:_MAX_FINDINGS]

    async def _read(self, data: MentorInput, out: MentorOutput, user_id: UUID) -> ReaderVerdict:
        """Look for an idle question, or moving on when they have just opened up."""
        if out.fallback_reason:
            return ReaderVerdict()
        return await self._reader.run(
            ReaderInput(
                user_message=data.user_message,
                reply=out.response_text,
                recent_turns=data.recent_turns,
                added=data.portrait.added,
            ),
            user_id=user_id,
        )

    async def _criticise(
        self, data: MentorInput, out: MentorOutput, user_id: UUID
    ) -> CriticVerdict | None:
        """Check a reply that rests on looked-up facts; others need no Critic."""
        if data.findings is None or out.fallback_reason:
            return None
        said = [t.user_message for t in data.recent_turns if t.user_message]
        return await self._critic.run(
            CriticInput(
                coach_output=CoachOutput(response_text=out.response_text),
                student_said=[*data.portrait.added, *said, data.user_message],
                intent_packet=IntentPacket(
                    session_theory="",
                    turn_intent="research",
                    specific_ask=data.user_message,
                    emotional_tenor="",
                    clarity_score=1.0,
                ),
                move="landscape_map",
                has_research=bool(data.findings),
                findings=data.findings,
            ),
            user_id=user_id,
        )
