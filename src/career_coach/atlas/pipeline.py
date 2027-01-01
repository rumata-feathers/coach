"""A turn of the career map: answer, save, then let the map grow (docs/atlas.md).

The reply goes out as a ``reply`` progress event as soon as it is checked and saved. The
turn then ends with the settled map, so the page can add what was found meanwhile.
"""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from career_coach.agents.critic import Critic
from career_coach.agents.explorer import cite
from career_coach.agents.supervisor import Supervisor
from career_coach.atlas.models import CareerMap, Exchange, Step, TurnView
from career_coach.atlas.repo import FLOW, AtlasRepo
from career_coach.atlas.systems import SYSTEMS, Calls, System
from career_coach.config import get_settings
from career_coach.llm.factory import LLMFactory
from career_coach.models.agent_io import (
    CoachOutput,
    CriticInput,
    CriticVerdict,
    Finding,
    SupervisorInput,
)
from career_coach.models.intent import IntentPacket
from career_coach.models.mentor import AddedNotes
from career_coach.pipeline.mentor import MentorPipeline
from career_coach.pipeline.progress import emit
from career_coach.pipeline.turn import TurnResult
from career_coach.production.facts import unsupported, without
from career_coach.web.client import WebSearchClient

logger = logging.getLogger("career_coach.atlas.pipeline")

_HISTORY = 40
_SAFETY_CHARS = 6000
WINNER = "scouts"


class AtlasPipeline(MentorPipeline):
    """Runs the chosen system for a real person. Same inputs as the mentor."""

    def __init__(self, factory: LLMFactory, *, web: WebSearchClient | None = None) -> None:
        """Build the system and the checks around it."""
        super().__init__(factory, web=web)
        self._system: System = SYSTEMS[WINNER](factory, look_up=self._search)
        self._guard = Supervisor(factory)
        self._fact_critic = Critic(factory)
        self._repo = AtlasRepo()

    async def _search(self, queries: list[str]) -> list[Finding]:
        emit("researcher", {"queries": queries})
        return await self._look_up(queries)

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
            self._session(user_id, session_id), self._repo.load(user_id)
        )
        new = added.notes if added else []
        notes = [*(n for n in saved.added if n not in new), *new]
        recent = await self._episodic.get_recent(session.session_id, limit=_HISTORY)
        view = TurnView(
            message=message,
            history=[
                Exchange(student=t.user_message or "", mentor=t.assistant_message or "")
                for t in recent
            ],
            map=saved.map,
            added=notes,
        )
        calls: Calls = []
        emit("coach")
        step = await self._system.reply(view, calls)
        emit("supervisor")
        event, verdict = await asyncio.gather(
            self._guard.run(
                SupervisorInput(
                    user_message=f"{message}\n{safety_text[:_SAFETY_CHARS]}".strip(),
                    response_text=step.reply,
                    specific_ask=message,
                    flow_used=FLOW,
                ),
                user_id=user_id,
            ),
            self._check_facts(view, step, user_id),
        )
        if verdict is not None and verdict.verdict != "pass":
            complaints = [*verdict.specific_complaints, verdict.suggested_fix or ""]
            step = await self._system.mend(view, step, [c for c in complaints if c], calls)
        text, citations = self._sourced(view, step)
        blocked = event.action == "block" and event.scripted_override
        if blocked:
            text, citations = event.scripted_override or text, []
        turn_id = await self._episodic.save_turn(
            session_id=session.session_id,
            user_id=user_id,
            user_message=message,
            assistant_message=text,
            intent_packet={
                "map": saved.map.model_dump(),
                "added": notes,
                "notes": step.notes,
                "citations": citations,
            },
            flow_used=FLOW,
            critic_verdicts=[verdict.model_dump()] if verdict else None,
            tokens_used={
                "input": sum(c.tokens_in for c in calls),
                "output": sum(c.tokens_out for c in calls),
            },
            deployment_version=get_settings().deployment_version,
        )
        drawn = (
            saved.map
            if blocked
            else await self._repo.grow(user_id, turn_id, step.edits, view.said())
        )
        result = TurnResult(
            response=text,
            turn_id=turn_id,
            session_id=session.session_id,
            citations=citations,
            portrait=drawn.model_dump(),
        )
        emit(
            "reply",
            {
                "response": text,
                "session_id": str(session.session_id),
                "citations": citations,
                "map": drawn.model_dump(),
            },
        )
        if not blocked:
            result.portrait = (
                await self._widen(view, saved.map, drawn, step, turn_id, user_id)
            ).model_dump()
        return result

    async def _widen(
        self,
        view: TurnView,
        before: CareerMap,
        drawn: CareerMap,
        step: Step,
        turn_id: UUID,
        user_id: UUID,
    ) -> CareerMap:
        """Grow the map after the reply. The reply is out, so a failure only costs branches."""
        try:
            seen = view.model_copy(update={"map": drawn})
            more = await self._system.grow(seen, before, step.explore, [])
            if not more.edits:
                return drawn
            return await self._repo.grow(user_id, turn_id, more.edits, view.said())
        except Exception:
            logger.exception("The map did not grow after turn %s.", turn_id)
            return drawn

    def _sourced(self, view: TurnView, step: Step) -> tuple[str, list[dict[str, object]]]:
        """Cut figures no page backs, and number the pages that are left."""
        said = " ".join([*view.added, *view.map.facts, view.said()])
        loose = unsupported(step.reply, [f.claim for f in step.findings], said)
        text = step.reply
        if loose:
            logger.info("Cut %d unsupported sentence(s).", len(loose))
            n = 1 if step.findings else None
            unknown = self._mentor.render_prompt("mentor_unknown.j2", n=n).strip()
            text = without(text, loose, instead=unknown)
        text, used = cite(text, [f.citations[0] for f in step.findings])
        return text, [c.model_dump(mode="json") for c in used]

    async def _check_facts(self, view: TurnView, step: Step, user_id: UUID) -> CriticVerdict | None:
        """The Critic reads every reply that rests on looked-up facts."""
        if not step.findings:
            return None
        return await self._fact_critic.run(
            CriticInput(
                coach_output=CoachOutput(response_text=step.reply),
                student_said=[*view.added, *(e.student for e in view.history), view.message],
                intent_packet=IntentPacket(
                    session_theory="",
                    turn_intent="research",
                    specific_ask=view.message,
                    emotional_tenor="",
                    clarity_score=1.0,
                ),
                move="landscape_map",
                has_research=True,
                findings=step.findings,
            ),
            user_id=user_id,
        )
