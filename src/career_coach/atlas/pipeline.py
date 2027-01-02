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
from career_coach.atlas.agents import Asker, Brancher
from career_coach.atlas.models import CareerMap, Exchange, Step, Task, TurnView, slug
from career_coach.atlas.repo import FLOW, AtlasRepo
from career_coach.atlas.systems import SYSTEMS, Calls, System
from career_coach.config import get_settings
from career_coach.graph import JobGraph, Offered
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
from career_coach.pipeline.progress import ProgressSink, emit, reset_sink, set_sink
from career_coach.pipeline.turn import TurnResult
from career_coach.production.facts import unsupported, without
from career_coach.web.client import WebSearchClient

logger = logging.getLogger("career_coach.atlas.pipeline")

_HISTORY = 40
_SAFETY_CHARS = 6000
WINNER = "backstage"


class AtlasPipeline(MentorPipeline):
    """Runs the chosen system for a real person. Same inputs as the mentor."""

    def __init__(self, factory: LLMFactory, *, web: WebSearchClient | None = None) -> None:
        """Build the system and the checks around it."""
        super().__init__(factory, web=web)
        self._factory = factory
        self._system: System = SYSTEMS[WINNER](factory, look_up=self._search)
        self._guard = Supervisor(factory)
        self._fact_critic = Critic(factory)
        self._repo = AtlasRepo()
        self._graph = JobGraph(factory)
        self._finds: list[Offered] = []

    async def process_turn(
        self,
        user_id: UUID,
        user_message: str,
        session_id: UUID | None = None,
        on_progress: ProgressSink | None = None,
        *,
        about: str = "",
    ) -> TurnResult:
        """Answer one message. ``about`` is the page key of the blob they have selected."""
        token = set_sink(on_progress)
        try:
            return await self._process(user_id, user_message, session_id, about=about)
        finally:
            reset_sink(token)

    async def branch(self, user_id: UUID, key: str, reach: float, *, me: bool) -> CareerMap:
        """Grow open blobs from the one they opened: work, or with ``me`` things about them.

        One quick call, without the advocate: these are for looking around, and are judged
        once the conversation gives reason to.
        """
        saved = await self._repo.load(user_id)
        name = saved.map.called(key)
        if not name or not saved.session_id:
            return saved.map
        view = TurnView(
            message=name,
            map=saved.map,
            history=await self._history(saved.session_id),
            added=saved.added,
            about=name,
        )
        if not me:
            view.known = await self._graph.related([name], reach=reach)
        task = Task(view=view, reach=reach, tapped=True)
        if me:
            offers = (await Asker(self._factory, []).run(task)).offers
            return await self._repo.change(user_id, lambda m: m.offering(offers, key))
        branches = (await Brancher(self._factory, []).run(task)).branches
        return await self._repo.change(user_id, lambda m: m.grown_from(key, branches))

    async def answer(self, user_id: UUID, key: str, yes: bool) -> CareerMap:
        """They tapped whether something on the map of them is true."""
        return await self._repo.change(user_id, lambda m: m.answered(key, yes))

    async def _history(self, session_id: UUID) -> list[Exchange]:
        recent = await self._episodic.get_recent(session_id, limit=_HISTORY)
        return [
            Exchange(student=t.user_message or "", mentor=t.assistant_message or "") for t in recent
        ]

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
        about: str = "",
    ) -> TurnResult:
        emit("understander")
        session, saved = await asyncio.gather(
            self._session(user_id, session_id), self._repo.load(user_id)
        )
        new = added.notes if added else []
        facts = saved.map.unknown(added.labels if added else [])
        drawn = saved.map.apply(facts, "")
        if facts.facts:
            # What a document says about them is on the map at once, before there is a reply.
            emit("map", {"map": drawn.model_dump()})
        notes = [*(n for n in saved.added if n not in new), *new]
        view = TurnView(
            message=message,
            history=await self._history(session.session_id),
            map=drawn,
            added=notes,
            whisper=saved.whisper,
            about=saved.map.called(about),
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
                "added": notes,
                "about": view.about,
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
        more = step.edits
        if facts.facts:  # the mentor would only repeat them in other words
            more = [e.model_copy(update={"facts": []}) for e in more]
        edits = [] if blocked else [facts, *more]
        drawn = await self._repo.grow(user_id, edits, view.said())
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
            settled = await self._widen(view, saved.map, drawn, step, user_id)
            result.portrait = settled.model_dump()
        return result

    async def _widen(
        self,
        view: TurnView,
        before: CareerMap,
        drawn: CareerMap,
        step: Step,
        user_id: UUID,
    ) -> CareerMap:
        """Grow the map after the reply. The reply is out, so a failure only costs branches."""
        try:
            names = [view.about, *(r.name for r in drawn.reasons.values() if r.pulls)]
            known = await self._graph.related([n for n in names if n], reach=0.5)
            seen = view.model_copy(update={"map": drawn, "known": known})
            more = await self._system.grow(seen, before, step, [])
            if not more.edits and not more.whisper:
                return drawn
            settled = await self._repo.grow(user_id, more.edits, view.said(), whisper=more.whisper)
            if not await self._repo.is_test(user_id):
                self._finds = _shareable(settled, before)
            return settled
        except Exception:
            logger.exception("The map did not grow.")
            return drawn

    async def drain_background(self) -> None:
        """Offer what this turn found to the shared graph, once the map has been sent."""
        finds, self._finds = self._finds, []
        if finds:
            await self._graph.offer(finds)

    def _sourced(self, view: TurnView, step: Step) -> tuple[str, list[dict[str, object]]]:
        """Cut figures no page backs, and number the pages that are left."""
        said = " ".join([*view.added, *view.map.facts, view.said()])
        loose = unsupported(step.reply, [f.claim for f in step.findings], said)
        text = step.reply
        if loose:
            logger.info("Cut %d unsupported sentence(s).", len(loose))
            unknown = self._mentor.render_prompt("atlas_unknown.j2").strip()
            text = f"{without(text, loose)}\n\n{unknown}".strip()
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


def _shareable(drawn: CareerMap, before: CareerMap) -> list[Offered]:
    """New branches that are worth a look for others: names only, nothing about the person."""
    pulls = {slug(r.name) for r in drawn.reasons.values() if r.pulls and r.standing != "wrong"}
    return [
        Offered(
            name=b.name,
            kind=b.kind,
            parent=b.parent,
            tags=[n for n in b.because if slug(n) in pulls],
        )
        for key, b in drawn.branches.items()
        if key not in before.branches and not b.refused_with
    ]
