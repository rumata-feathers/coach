"""Core turn processing pipeline — LangGraph StateGraph implementation.

Implements the ``process_turn`` pseudocode from SPEC §10 as a LangGraph
StateGraph.  All agent logic is unchanged; this module re-expresses the
control flow (routing, retries, fan-out) as graph edges instead of
hand-rolled conditionals.

Nodes (per TASKS_v1.md §9):
  ``understander``, ``orchestrator``, ``coach``, ``researcher``,
  ``devils_advocate``, ``synthesizer``, ``critic``, ``supervisor``,
  ``onboarding``, ``profiler_dispatch``.

Plus structural nodes: ``load_context``, ``clarification_reply``,
``coach_escalation``, ``persist``, ``session_update``.

v2 cognition (``COGNITION_ENABLED``, default on) replaces the Orchestrator:
  understander → cognition (Session Theorist ∥ User Modeler) → navigator,
  and the Directive's move picks the route. Until the Milestone A producers
  land, ``deliberate`` runs Flow C and every other move runs Flow B.

Flow routing:
  A  : coach → supervisor → persist
  B  : coach ⇆ critic (loop, max 3) → supervisor → persist
  C  : researcher ∥ coach (fan-out) → devils_advocate → synthesizer
       ⇆ critic (loop, max 2) → supervisor → persist
  onboarding: onboarding → supervisor → persist
  explore: explore → [explorer_research →] explorer [⇆ explorer_critic] → supervisor
       → persist. Reached straight from the understander when the message asks
       what exists in the job market, so overviews need three model calls.
  clarification: clarification_reply → END (skips full pipeline)
"""

from __future__ import annotations

import asyncio
import json
import logging
import operator
from collections.abc import Coroutine
from dataclasses import dataclass, field
from typing import Annotated, Any
from uuid import UUID, uuid4

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import TypedDict

from career_coach.agents.checkpointer import Checkpointer
from career_coach.agents.coach import Coach
from career_coach.agents.critic import Critic
from career_coach.agents.devils_advocate import DevilsAdvocate
from career_coach.agents.elicitor import Elicitor
from career_coach.agents.explorer import Explorer
from career_coach.agents.orchestrator import Orchestrator
from career_coach.agents.profiler import Profiler
from career_coach.agents.researcher import Researcher
from career_coach.agents.session_theorist import SessionTheorist
from career_coach.agents.supervisor import Supervisor
from career_coach.agents.synthesizer import Synthesizer
from career_coach.agents.understander import Understander
from career_coach.agents.user_modeler import UserModeler, UserModelerAudit
from career_coach.cognition.context_slicing import Consumer, context_slice_for
from career_coach.cognition.navigator import (
    MAX_QUESTION_TURNS,
    Navigator,
    NavigatorInput,
    fallback_directive,
)
from career_coach.cognition.repo import CognitionRepo
from career_coach.config import get_settings
from career_coach.db import get_pool
from career_coach.llm.factory import LLMFactory
from career_coach.memory.episodic import EpisodicRepo, Session
from career_coach.memory.semantic import SemanticRepo
from career_coach.memory.structured import StructuredFactsRepo
from career_coach.models.agent_io import (
    CoachInput,
    CoachOutput,
    CriticInput,
    DevilsAdvocateInput,
    DevilsAdvocateOutput,
    ResearchBrief,
    ResearcherInput,
    SupervisorEvent,
    SupervisorInput,
    SynthesizedResponse,
    SynthesizerInput,
    UnderstanderInput,
)
from career_coach.models.cognition import (
    Contradiction,
    OpenQuestion,
    ReExaminationCard,
    SessionTheory,
    UserView,
)
from career_coach.models.cognition_io import (
    ProducerInput,
    ProducerOutput,
    SessionTheoristInput,
    UserModelerInput,
)
from career_coach.models.directive import Directive, Mode
from career_coach.models.explorer import LEVEL_RULES, ExplorerInput, ExplorerOutput
from career_coach.models.intent import IntentPacket
from career_coach.models.user_model import TurnSummary
from career_coach.pipeline.onboarding import OnboardingPipeline, OnboardingPolicy
from career_coach.pipeline.progress import ProgressSink, emit, reset_sink, set_sink, tracked
from career_coach.production.prechecks import run_prechecks

logger = logging.getLogger("career_coach.pipeline.turn")

_MAX_COACH_RETRIES = 3  # Flow B: 1 attempt + 2 retries
_UNCHECKED_NOTE = (
    "I couldn't check every figure and date here, so confirm them before you rely on them."
)
_MAX_SYNTH_RETRIES = 2  # Flow C Synthesizer loop: 1 attempt + 1 retry
_ASKED_LOOKBACK = 40  # turns searched for questions already asked
_FLOW_C_BUDGET_S = 25.0  # §7.2 latency budget

# v2 move → flow. calibrated_partial and answer_grounded use the Coach (Flow B)
# until A6 makes the Coach Directive-aware.
_FLOW_FOR_MOVE = {
    "deliberate": "C",
    "elicit": "elicit",
    "checkpoint": "checkpoint",
    "landscape_map": "explore",
}
_PRODUCER_FOR_FLOW = {
    "C": "synthesizer",
    "elicit": "elicitor",
    "checkpoint": "checkpointer",
    "explore": "explorer",
}
_MAX_EXPLORER_ATTEMPTS = 2  # researched levels: 1 attempt + 1 after a Critic reject
_QUESTION_FLOWS = {"elicit", "clarification", "meet"}

# Appended to response when Supervisor action is "warn".
_SUPERVISOR_CAVEAT = (
    "\n\n*Note: some aspects of this response may benefit from additional "
    "verification. If you have concerns, consider consulting a relevant expert.*"
)


# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------


class TurnState(TypedDict, total=False):
    """Full mutable state threaded through every node in the turn graph.

    Fields are ``NotRequired`` (``total=False``) so nodes only return the
    subset they modify; the graph merges partial updates.  The
    ``critic_verdicts`` field uses an ``Annotated`` reducer so each Critic
    call *appends* rather than overwrites.
    """

    # ---- inputs ----
    user_id: UUID
    user_message: str
    session_id_opt: UUID | None

    # ---- context (load_context) ----
    session: Session
    user_facts: dict[str, Any]
    active_hypotheses: list[Any]
    recent_turns: list[Any]
    fact_count: int

    # ---- understander ----
    intent_packet: IntentPacket

    # ---- v2 cognition ----
    turn_index: int
    session_mode: Mode
    turns_since_checkpoint: int
    user_view: UserView | None
    session_theory_v2: SessionTheory | None
    theory_is_fallback: bool
    new_contradictions: list[Contradiction]
    cognition_error: str | None
    cognition_tokens: tuple[int, int]
    directive: Directive | None
    directive_id: UUID | None
    user_view_id: UUID | None
    session_theory_id: UUID | None
    producer_out: ProducerOutput | None
    explorer_attempt: int
    critic_feedback_explorer: str | None

    # ---- orchestrator ----
    flow: str
    is_new_user: bool
    is_flow_c: bool

    # ---- coach ----
    coach_out: CoachOutput
    coach_attempt: int
    critic_feedback_ab: str | None

    # ---- flow C ----
    research_brief: ResearchBrief | None
    research_brief_id: UUID | None
    da_out: DevilsAdvocateOutput | None
    da_output_dict: dict[str, Any] | None
    synth_out: SynthesizedResponse | None
    synth_attempt: int
    critic_feedback_c: str | None
    synth_output_dict: dict[str, Any] | None
    chart_specs_list: list[dict[str, Any]] | None

    # ---- critic (accumulates across retries) ----
    critic_verdicts: Annotated[list[dict[str, Any]], operator.add]

    # ---- supervisor ----
    supervisor_event: SupervisorEvent | None

    # ---- final ----
    final_response: str
    turn_id: UUID | None
    clarification_only: bool


# ---------------------------------------------------------------------------
# TurnResult — public return type (unchanged from v0)
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class TurnResult:
    """Result returned by :func:`process_turn`."""

    response: str
    turn_id: UUID | None
    session_id: UUID
    clarification_only: bool = False
    chart_specs: list[dict[str, Any]] = field(default_factory=list)
    citations: list[dict[str, Any]] = field(default_factory=list)
    options: list[dict[str, Any]] = field(default_factory=list)
    path: list[str] = field(default_factory=list)
    more: bool = False  # a list the student can ask to see other options for
    portrait: dict[str, list[str]] = field(default_factory=dict)  # mentor only


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------


def _student_said(state: TurnState) -> list[str]:
    """The student's own messages from the recent turns, latest last."""
    earlier = [t.user_message for t in state.get("recent_turns", []) if t.user_message]
    return [*earlier, state["user_message"]]


class TurnPipeline:
    """Stateless service that processes one user turn end-to-end.

    Instantiate once at app start-up and reuse across requests.
    Internally uses a compiled LangGraph :class:`StateGraph`.
    """

    def __init__(self, factory: LLMFactory, *, cognition_enabled: bool | None = None) -> None:
        """Build agents and compile the graph.

        Args:
            factory: LLM client factory shared by every agent.
            cognition_enabled: Use the v2 cognition layer. ``None`` reads
                ``COGNITION_ENABLED`` from settings.
        """
        self._factory = factory
        self._cognition_enabled = (
            get_settings().cognition_enabled if cognition_enabled is None else cognition_enabled
        )
        self._cognition_repo = CognitionRepo()
        self._session_theorist = SessionTheorist(factory)
        self._user_modeler = UserModeler(factory)
        self._user_modeler_audit = UserModelerAudit(factory)
        self._navigator = Navigator()
        self._elicitor = Elicitor(factory)
        self._checkpointer = Checkpointer(factory)
        self._explorer = Explorer(factory)
        self._structured = StructuredFactsRepo()
        self._episodic = EpisodicRepo()
        self._semantic = SemanticRepo()
        self._understander = Understander(factory)
        self._orchestrator = Orchestrator()
        self._onboarding_policy = OnboardingPolicy()
        self._onboarding_pipeline = OnboardingPipeline(factory)
        self._coach = Coach(factory)
        self._critic = Critic(factory)
        self._supervisor = Supervisor(factory)
        self._profiler = Profiler(factory)
        # Researcher is initialised lazily so Tavily key not required at startup.
        self._researcher: Researcher | None = None
        self._devils_advocate = DevilsAdvocate(factory)
        self._synthesizer = Synthesizer(factory)
        # Background task tracking (prevents GC before completion).
        self._background_tasks: set[asyncio.Task[Any]] = set()
        # Compile the graph once at construction time.
        self._graph: CompiledStateGraph[TurnState, None, TurnState, TurnState] = self._build_graph()

    # -------------------------------------------------------------------------
    # Public entry point
    # -------------------------------------------------------------------------

    async def process_turn(
        self,
        user_id: UUID,
        user_message: str,
        session_id: UUID | None = None,
        on_progress: ProgressSink | None = None,
    ) -> TurnResult:
        """Run one user turn through the full agent graph.

        Args:
            user_id: The user whose profile is used and updated.
            user_message: Raw text from the user.
            session_id: Optional existing session. Creates a new one if ``None``.
            on_progress: Called with a :class:`ProgressEvent` as each step starts.

        Returns:
            :class:`TurnResult` with the assistant response and turn metadata.
        """
        initial_state: TurnState = {
            "user_id": user_id,
            "user_message": user_message,
            "session_id_opt": session_id,
            "user_facts": {},
            "active_hypotheses": [],
            "recent_turns": [],
            "fact_count": 0,
            "flow": "B",
            "is_new_user": False,
            "is_flow_c": False,
            "coach_attempt": 0,
            "synth_attempt": 0,
            "critic_verdicts": [],
            "clarification_only": False,
            "research_brief": None,
            "research_brief_id": None,
            "da_out": None,
            "da_output_dict": None,
            "synth_out": None,
            "critic_feedback_ab": None,
            "critic_feedback_c": None,
            "synth_output_dict": None,
            "chart_specs_list": None,
            "supervisor_event": None,
            "final_response": "",
            "turn_id": None,
            "directive": None,
            "directive_id": None,
            "user_view_id": None,
            "session_theory_id": None,
            "cognition_error": None,
            "cognition_tokens": (0, 0),
            "new_contradictions": [],
            "producer_out": None,
            "explorer_attempt": 0,
            "critic_feedback_explorer": None,
        }

        token = set_sink(on_progress)
        try:
            result_state: dict[str, Any] = await self._graph.ainvoke(initial_state)
        finally:
            reset_sink(token)

        session: Session = result_state["session"]
        synth_dict: dict[str, Any] = result_state.get("synth_output_dict") or {}
        explored = result_state.get("producer_out")
        is_map = isinstance(explored, ExplorerOutput)
        directive: Directive | None = result_state.get("directive")
        return TurnResult(
            response=result_state.get("final_response", ""),
            turn_id=result_state.get("turn_id"),
            session_id=session.session_id,
            clarification_only=result_state.get("clarification_only", False),
            chart_specs=result_state.get("chart_specs_list") or [],
            citations=(
                [c.model_dump(mode="json") for c in explored.citations]
                if isinstance(explored, ExplorerOutput)
                else synth_dict.get("citations") or []
            ),
            options=(
                [o.model_dump() for o in explored.options]
                if isinstance(explored, ExplorerOutput)
                else []
            ),
            more=(
                result_state.get("flow") == "explore"
                and directive is not None
                and directive.scope.topic_level in ("market", "field", "branch")
            ),
            path=directive.scope.topic_path if is_map and directive is not None else [],
        )

    # -------------------------------------------------------------------------
    # Graph construction
    # -------------------------------------------------------------------------

    def _build_graph(self) -> CompiledStateGraph[TurnState, None, TurnState, TurnState]:
        """Compile the turn StateGraph.  Called once in ``__init__``."""
        g: StateGraph[TurnState, None, TurnState, TurnState] = StateGraph(TurnState)

        # --- Register nodes ---
        g.add_node("load_context", self._node_load_context)
        g.add_node("understander", tracked("understander", self._node_understander))
        g.add_node("clarification_reply", self._node_clarification_reply)
        g.add_node("orchestrator", tracked("orchestrator", self._node_orchestrator))
        g.add_node("cognition", tracked("cognition", self._node_cognition))
        g.add_node("navigator", tracked("navigator", self._node_navigator))
        g.add_node("elicitor", tracked("elicitor", self._node_elicitor))
        g.add_node("checkpointer", tracked("checkpointer", self._node_checkpointer))
        g.add_node("explore", tracked("explore", self._node_explore))
        g.add_node("explorer_research", tracked("researcher", self._node_explorer_research))
        g.add_node("explorer", tracked("explorer", self._node_explorer))
        g.add_node("explorer_critic", tracked("critic", self._node_explorer_critic))
        g.add_node("onboarding", tracked("onboarding", self._node_onboarding))
        g.add_node("researcher", tracked("researcher", self._node_researcher))
        g.add_node("coach", tracked("coach", self._node_coach))
        g.add_node("coach_escalation", tracked("coach_escalation", self._node_coach_escalation))
        g.add_node("devils_advocate", tracked("devils_advocate", self._node_devils_advocate))
        g.add_node("synthesizer", tracked("synthesizer", self._node_synthesizer))
        g.add_node("critic", tracked("critic", self._node_critic))
        g.add_node("supervisor", tracked("supervisor", self._node_supervisor))
        g.add_node("persist", self._node_persist)
        g.add_node("session_update", self._node_session_update)
        g.add_node("profiler_dispatch", self._node_profiler_dispatch)

        # --- Entry point ---
        g.add_edge(START, "load_context")
        g.add_edge("load_context", "understander")

        # --- After understander: clarification short-circuit or main path ---
        g.add_conditional_edges("understander", self._route_understander)
        # Clarification flows through supervisor (spec §10: runs on every flow)
        # but skips persist/session_update (already persisted by clarification_reply).
        g.add_edge("clarification_reply", "supervisor")

        # --- After orchestrator: route to onboarding, Flow A/B (coach only),
        #     or Flow C fan-out (researcher + coach in parallel) ---
        g.add_edge("orchestrator", "orchestrator_route")
        # v2: cognition → navigator → the same move-based fan-out bridge.
        g.add_edge("cognition", "navigator")
        g.add_edge("navigator", "orchestrator_route")
        g.add_node("orchestrator_route", lambda s: {})  # no-op fan-out bridge
        g.add_conditional_edges(
            "orchestrator_route",
            self._route_orchestrator,
        )

        # Onboarding and the v2 producers converge to supervisor
        g.add_edge("onboarding", "supervisor")
        g.add_edge("elicitor", "supervisor")
        g.add_edge("checkpointer", "supervisor")

        # Career-tree turns: overviews go straight to the Explorer; concrete jobs
        # are researched first and pass the Critic afterwards.
        g.add_edge("explore", "orchestrator_route")
        g.add_edge("explorer_research", "explorer")
        g.add_conditional_edges("explorer", self._route_explorer)
        g.add_conditional_edges("explorer_critic", self._route_explorer_critic)

        # Researcher (Flow C only) always feeds into devils_advocate fan-in
        g.add_edge("researcher", "devils_advocate")

        # Coach: route depends on flow
        g.add_conditional_edges("coach", self._route_coach)

        # Coach escalation (Flow B retry exhausted) → supervisor
        g.add_edge("coach_escalation", "supervisor")

        # Flow C: DA → synthesizer → critic (loop)
        g.add_edge("devils_advocate", "synthesizer")
        g.add_edge("synthesizer", "critic")
        g.add_conditional_edges("critic", self._route_critic)

        # Supervisor → persist → session_update → profiler_dispatch → END
        # (clarification turns skip persist/session_update — already done above)
        g.add_conditional_edges("supervisor", self._route_supervisor)
        g.add_edge("persist", "session_update")
        g.add_edge("session_update", "profiler_dispatch")
        g.add_edge("profiler_dispatch", END)

        return g.compile()

    # -------------------------------------------------------------------------
    # Node implementations
    # -------------------------------------------------------------------------

    async def _node_load_context(self, state: TurnState) -> dict[str, Any]:
        """Steps 1-2: Get or create session, load context."""
        session = await self._get_or_create_session(state["user_id"], state.get("session_id_opt"))
        user_facts = await self._structured.get_all(state["user_id"])
        active_hypotheses = await self._semantic.get_active(state["user_id"])
        recent_turns = await self._episodic.get_recent(session.session_id, limit=5)
        return {
            "session": session,
            "user_facts": user_facts,
            "active_hypotheses": active_hypotheses,
            "recent_turns": recent_turns,
            "fact_count": len(user_facts),
        }

    async def _node_understander(self, state: TurnState) -> dict[str, Any]:
        """Step 3: Understander → IntentPacket."""
        session: Session = state["session"]
        path: list[str] = next(
            (t.topic_path for t in reversed(state.get("recent_turns", [])) if t.topic_path), []
        )
        intent_packet = await self._understander.run(
            UnderstanderInput(
                user_message=state["user_message"],
                session_id=session.session_id,
                session_theory=session.session_theory,
                recent_turns=state.get("recent_turns", []),
                user_facts=state.get("user_facts", {}),
                current_path=path,
            ),
            user_id=state["user_id"],
        )
        # Cues in this message ("a 2:1 from Leeds") count now, before the Profiler
        # stores them; stored facts win.
        facts = dict(state.get("user_facts", {}))
        if intent_packet.country and not {"country", "location"} & facts.keys():
            facts["country"] = intent_packet.country
        if intent_packet.life_stage:
            facts["stage_now"] = intent_packet.life_stage
        return {"intent_packet": intent_packet, "user_facts": facts}

    async def _node_clarification_reply(self, state: TurnState) -> dict[str, Any]:
        """Step 4 (short-circuit): Save clarification question, skip full pipeline."""
        intent_packet: IntentPacket = state["intent_packet"]
        session: Session = state["session"]
        turn_id = await self._episodic.save_turn(
            session_id=session.session_id,
            user_id=state["user_id"],
            user_message=state["user_message"],
            assistant_message=intent_packet.clarification_question,
            intent_packet=intent_packet.model_dump(),
            flow_used="clarification",
            critic_verdicts=None,
            tokens_used=None,
            deployment_version=get_settings().deployment_version,
        )
        return {
            "final_response": intent_packet.clarification_question,
            "turn_id": turn_id,
            "clarification_only": True,
        }

    async def _node_orchestrator(self, state: TurnState) -> dict[str, Any]:
        """Step 5: OnboardingPolicy + Orchestrator → flow."""
        is_new = await self._onboarding_policy.is_new_user(state["user_id"])
        intent_packet: IntentPacket = state["intent_packet"]
        flow = self._orchestrator.decide(
            intent_packet, is_new_user=is_new, fact_count=state.get("fact_count", 0)
        )
        logger.debug(
            "Orchestrator chose flow %s (is_new=%s, fact_count=%d).",
            flow,
            is_new,
            state.get("fact_count", 0),
        )
        return {"flow": flow, "is_new_user": is_new, "is_flow_c": flow == "C"}

    async def _node_cognition(self, state: TurnState) -> dict[str, Any]:
        """v2: load the prior user model, then Session Theorist ∥ User Modeler."""
        session: Session = state["session"]
        user_id = state["user_id"]
        intent: IntentPacket = state["intent_packet"]
        recent = state.get("recent_turns", [])
        turn_index = recent[-1].turn_index + 1 if recent else 0
        base: dict[str, Any] = {"turn_index": turn_index, "session_mode": "coach"}
        try:
            repo = self._cognition_repo
            snapshot = await repo.latest_user_view(user_id) or UserView()
            stored = await repo.open_questions(user_id)
            prior_view = snapshot.model_copy(
                update={
                    "facts": state.get("user_facts", {}),
                    "hypotheses": state.get("active_hypotheses", []),
                    "open_questions_queue": [
                        q for q in snapshot.open_questions_queue if q.source == "modeler"
                    ]
                    + stored,
                }
            )
            prior_theory = await repo.latest_session_theory(session.session_id)
            since, has_checkpoint = await repo.turns_since_checkpoint(session.session_id)
            if has_checkpoint and since == 0:
                # The previous turn was a checkpoint: this message is the reply.
                await repo.record_checkpoint_response(user_id, state["user_message"])
            mode = await repo.get_session_mode(session.session_id)
            base.update(session_mode=mode, turns_since_checkpoint=since)

            theory_res, (model_res, view, new_contras) = await asyncio.gather(
                self._session_theorist.run(
                    SessionTheoristInput(
                        user_message=state["user_message"],
                        intent=intent,
                        recent_turns=recent,
                        prior_theory=prior_theory,
                        context=context_slice_for(Consumer.SESSION_THEORIST, prior_view),
                        turn_index=turn_index,
                    ),
                    user_id=user_id,
                ),
                self._user_modeler.run(
                    UserModelerInput(
                        user_message=state["user_message"],
                        intent=intent,
                        recent_turns=recent,
                        prior_view=prior_view,
                        turn_index=turn_index,
                    ),
                    user_id=user_id,
                ),
            )
        except Exception as exc:
            logger.exception("Cognition failed; falling back to elicit.")
            return {**base, "cognition_error": f"cognition: {type(exc).__name__}"}

        return {
            **base,
            "user_view": view,
            "session_theory_v2": theory_res.value,
            "theory_is_fallback": theory_res.fallback_reason is not None,
            "new_contradictions": new_contras,
            "cognition_error": (
                f"user_modeler: {model_res.fallback_reason}" if model_res.fallback_reason else None
            ),
            "cognition_tokens": (
                theory_res.tokens_in + model_res.tokens_in,
                theory_res.tokens_out + model_res.tokens_out,
            ),
        }

    async def _node_navigator(self, state: TurnState) -> dict[str, Any]:
        """v2: turn contradictions into cards, pick the move, persist cognition rows."""
        user_id = state["user_id"]
        session: Session = state["session"]
        intent: IntentPacket = state["intent_packet"]
        view: UserView | None = state.get("user_view")
        theory: SessionTheory | None = state.get("session_theory_v2")
        mode: Mode = state.get("session_mode", "coach")
        turn_index = state.get("turn_index", 0)
        error = state.get("cognition_error")
        repo = self._cognition_repo
        result: dict[str, Any] = {}

        if view is not None:
            view = await self._save_cards(user_id, view, state.get("new_contradictions", []))

            view = view.without_asked(
                [t.assistant_message or "" for t in await self._session_turns(session)]
            )

        if error is not None or view is None or theory is None:
            directive = fallback_directive(
                reason=error or "cognition produced no state",
                specific_ask=intent.specific_ask,
                view=view,
                mode=mode,
            )
        else:
            directive = self._navigator.decide(
                NavigatorInput(
                    intent=intent,
                    session_theory=theory,
                    theory_is_fallback=state.get("theory_is_fallback", False),
                    user_view=view,
                    turn_index=turn_index,
                    turns_since_checkpoint=state.get("turns_since_checkpoint", 0),
                    session_mode=mode,
                    question_turns=self._question_turns(state),
                )
            )
        logger.info("Navigator: move=%s rule=%s", directive.move, directive.rule)
        emit("navigator", {"move": directive.move, "rule": directive.rule})

        try:
            directive_id = await repo.save_directive(user_id, directive)
            directive = directive.model_copy(update={"directive_id": directive_id})
            result["directive_id"] = directive_id
            if view is not None and error is None:
                result["user_view_id"] = await repo.save_user_view(user_id, view)
            if theory is not None and not state.get("theory_is_fallback", False):
                result["session_theory_id"] = await repo.save_session_theory(
                    session.session_id, theory
                )
        except Exception:
            logger.exception("Failed to persist cognition rows; continuing.")

        flow = _FLOW_FOR_MOVE.get(directive.move, "B")
        return {
            **result,
            "user_view": view,
            "directive": directive,
            "flow": flow,
            "is_flow_c": flow == "C",
        }

    @staticmethod
    def _question_turns(state: TurnState) -> int:
        """How many of the recent replies were only a question."""
        return sum(t.flow in _QUESTION_FLOWS for t in state.get("recent_turns", []))

    async def _node_explore(self, state: TurnState) -> dict[str, Any]:
        """Open one level of the career tree without running the cognition agents."""
        intent: IntentPacket = state["intent_packet"]
        session: Session = state["session"]
        user_id = state["user_id"]
        recent = state.get("recent_turns", [])
        repo = self._cognition_repo
        mode: Mode = "coach"
        since = 0
        try:
            since, has_checkpoint = await repo.turns_since_checkpoint(session.session_id)
            if has_checkpoint and since == 0:
                await repo.record_checkpoint_response(user_id, state["user_message"])
            mode = await repo.get_session_mode(session.session_id)
        except Exception:
            logger.exception("Could not load session state; exploring without it.")
        directive = self._navigator.explore(
            intent.topic_level,
            intent.topic_path,
            intent.specific_ask,
            needs_facts=intent.needs_facts,
            mode=mode,
        )
        logger.info("Navigator: move=%s rule=%s", directive.move, directive.rule)
        emit("navigator", {"move": directive.move, "rule": directive.rule})
        directive_id: UUID | None = None
        try:
            directive_id = await repo.save_directive(user_id, directive)
            directive = directive.model_copy(update={"directive_id": directive_id})
        except Exception:
            logger.exception("Failed to persist the directive; continuing.")
        return {
            "turn_index": recent[-1].turn_index + 1 if recent else 0,
            "session_mode": mode,
            "turns_since_checkpoint": since,
            "directive": directive,
            "directive_id": directive_id,
            "flow": "meet" if self._should_meet(state) else "explore",
        }

    @staticmethod
    def _should_meet(state: TurnState) -> bool:
        """Ask who they are before the first list, but only when we know nothing.

        Without this every stranger who taps the same field gets the same list.
        A direct question about pay or one job is answered straight away.
        """
        intent: IntentPacket = state["intent_packet"]
        overview = intent.topic_level in ("market", "field", "branch")
        known = state.get("user_facts", {}).keys() - {"country"} or state.get("active_hypotheses")
        return overview and not (intent.needs_facts or known or state.get("recent_turns"))

    async def _node_explorer_research(self, state: TurnState) -> dict[str, Any]:
        """Look up one concrete job or application before writing about it."""
        directive = self._directive(state)
        where = " > ".join(directive.scope.topic_path)
        brief = await self._get_researcher().run(
            ResearcherInput(
                question=f"{where}: {directive.scope.primary_question}",
                user_facts=state.get("user_facts", {}),
                student_said=_student_said(state),
                depth="focused",
            ),
            user_id=state["user_id"],
        )
        return {"research_brief": brief, "research_brief_id": brief.brief_id}

    async def _node_explorer(self, state: TurnState) -> dict[str, Any]:
        """``landscape_map``: write one level of the career tree."""
        directive = self._directive(state)
        level = directive.scope.topic_level
        if level == "none":  # the Navigator never emits this; keep mypy and readers honest
            raise RuntimeError("explorer reached without a topic level")
        view = UserView(
            facts=state.get("user_facts", {}), hypotheses=state.get("active_hypotheses", [])
        )
        known = context_slice_for(Consumer.EXPLORER, view)
        out = await self._explorer.run(
            ExplorerInput(
                level="meet" if state.get("flow") == "meet" else level,
                path=directive.scope.topic_path,
                user_message=state["user_message"],
                specific_ask=directive.scope.primary_question,
                user_facts=known.facts or {},
                interests=[h.statement for h in known.hypotheses or []],
                recent_turns=state.get("recent_turns", []),
                research=state.get("research_brief"),
                critic_feedback=state.get("critic_feedback_explorer"),
            ),
            user_id=state["user_id"],
        )
        return {
            "final_response": out.response_text,
            "producer_out": out,
            "explorer_attempt": state.get("explorer_attempt", 0) + 1,
        }

    async def _node_explorer_critic(self, state: TurnState) -> dict[str, Any]:
        """Check a researched reply against what was actually found."""
        brief = state.get("research_brief")
        verdict = await self._critic.run(
            CriticInput(
                coach_output=CoachOutput(response_text=state["final_response"]),
                user_facts=state.get("user_facts", {}),
                student_said=_student_said(state),
                intent_packet=state["intent_packet"],
                move="landscape_map",
                has_research=bool(brief and brief.findings),
                findings=brief.findings if brief else [],
            ),
            user_id=state["user_id"],
        )
        result: dict[str, Any] = {"critic_verdicts": [verdict.model_dump()]}
        if verdict.verdict != "pass":
            result["critic_feedback_explorer"] = "; ".join(
                [*verdict.specific_complaints, verdict.suggested_fix or ""]
            ).strip("; ")
        return result

    @staticmethod
    def _directive(state: TurnState) -> Directive:
        directive = state.get("directive")
        if directive is None:
            raise RuntimeError("producer reached without a Directive")
        return directive

    async def _session_turns(self, session: Session) -> list[TurnSummary]:
        """This session's turns, further back than the prompts see; [] on failure."""
        try:
            return await self._episodic.get_recent(session.session_id, limit=_ASKED_LOOKBACK)
        except Exception:
            logger.exception("Could not load earlier turns; questions may repeat.")
            return []

    async def _save_cards(
        self, user_id: UUID, view: UserView, contradictions: list[Contradiction]
    ) -> UserView:
        """Persist a re-examination card per new contradiction and queue it."""
        queued: list[OpenQuestion] = []
        for c in contradictions:
            question = c.suggested_question or f"Can we look at this together: {c.summary}?"
            try:
                card_id = await self._cognition_repo.save_card(
                    ReExaminationCard(
                        user_id=user_id,
                        contradiction_summary=c.summary,
                        target_hypothesis_id=c.target_hypothesis_id,
                        target_fact_key=c.target_fact_key,
                        suggested_question=question,
                    )
                )
            except Exception:
                logger.exception("Failed to save re-examination card.")
                continue
            queued.append(
                OpenQuestion(question=question, priority=1, source="reactive", card_id=card_id)
            )
        if not queued:
            return view
        return view.model_copy(update={"open_questions_queue": queued + view.open_questions_queue})

    async def _node_elicitor(self, state: TurnState) -> dict[str, Any]:
        """v2 ``elicit``: one reflection, one question, no advice."""
        out = await self._elicitor.run(
            self._producer_input(state, Consumer.ELICITOR), user_id=state["user_id"]
        )
        return {"final_response": out.response_text, "producer_out": out}

    async def _node_checkpointer(self, state: TurnState) -> dict[str, Any]:
        """v2 ``checkpoint``: play the user model back for correction."""
        out = await self._checkpointer.run(
            self._producer_input(state, Consumer.CHECKPOINTER), user_id=state["user_id"]
        )
        return {"final_response": out.response_text, "producer_out": out}

    def _producer_input(self, state: TurnState, consumer: Consumer) -> ProducerInput:
        directive = self._directive(state)
        view = state.get("user_view") or UserView(
            facts=state.get("user_facts", {}), hypotheses=state.get("active_hypotheses", [])
        )
        return ProducerInput(
            directive=directive,
            user_message=state["user_message"],
            context=context_slice_for(consumer, view, state.get("session_theory_v2")),
            recent_turns=state.get("recent_turns", []),
            turn_index=state.get("turn_index", 0),
        )

    async def _node_onboarding(self, state: TurnState) -> dict[str, Any]:
        """Onboarding flow (step 6 — onboarding path)."""
        session: Session = state["session"]
        coach_out = await self._onboarding_pipeline.process_turn(
            user_id=state["user_id"],
            session_id=session.session_id,
            user_message=state["user_message"],
            intent_packet=state["intent_packet"],
            user_facts=state.get("user_facts", {}),
            recent_turns=state.get("recent_turns", []),
        )
        return {"coach_out": coach_out}

    async def _node_researcher(self, state: TurnState) -> dict[str, Any]:
        """Flow C Phase 1a: Researcher → ResearchBrief.

        Runs in parallel with ``coach`` node via LangGraph fan-out.
        Fan-in at ``devils_advocate``.
        """
        researcher_input = ResearcherInput(
            question=state["intent_packet"].specific_ask,
            user_facts=state.get("user_facts", {}),
            student_said=_student_said(state),
            depth="deep",
        )
        research_brief = await self._get_researcher().run(
            researcher_input, user_id=state["user_id"]
        )
        result: dict[str, Any] = {"research_brief": research_brief}
        if research_brief and research_brief.brief_id:
            result["research_brief_id"] = research_brief.brief_id
        return result

    async def _node_coach(self, state: TurnState) -> dict[str, Any]:
        """Flow A/B/C Phase 1b: Coach → CoachOutput.

        For Flow C, runs in parallel with ``researcher`` via fan-out.
        For Flow B, re-uses ``critic_feedback_ab`` on retry iterations.
        """
        flow = state.get("flow", "B")
        attempt = state.get("coach_attempt", 0)
        # Only provide critic_feedback on Flow B retries (not Flow A or C).
        critic_feedback = state.get("critic_feedback_ab") if flow == "B" else None

        coach_input = CoachInput(
            intent_packet=state["intent_packet"],
            user_facts=state.get("user_facts", {}),
            active_hypotheses=state.get("active_hypotheses", []),
            recent_turns=state.get("recent_turns", []),
            critic_feedback=critic_feedback,
            **self._coach_v2_fields(state),
        )
        coach_out = await self._coach.run(coach_input, user_id=state["user_id"])
        return {"coach_out": coach_out, "coach_attempt": attempt + 1}

    async def _node_coach_escalation(self, state: TurnState) -> dict[str, Any]:
        """Flow B retries exhausted: send the last draft, marked as unresolved.

        Asking the student to start over helps nobody. If the open complaint is
        an unsupported claim, the reply tells them to check it.
        """
        logger.warning("Coach retry limit reached; sending the last draft.")
        draft: CoachOutput = state["coach_out"]
        text = draft.response_text
        modes = (state.get("critic_verdicts") or [{}])[-1].get("failure_modes", [])
        if "false_confidence" in modes:
            text = f"{text}\n\n{_UNCHECKED_NOTE}"
        return {
            "coach_out": draft.model_copy(
                update={
                    "response_text": text,
                    "uncertainty_flags": [*draft.uncertainty_flags, "critic_unresolved"],
                }
            )
        }

    def _coach_v2_fields(self, state: TurnState) -> dict[str, Any]:
        """Directive and Coach context slice for v2 turns; empty for v1 routing."""
        directive: Directive | None = state.get("directive")
        if directive is None:
            return {}
        view = state.get("user_view") or UserView(
            facts=state.get("user_facts", {}), hypotheses=state.get("active_hypotheses", [])
        )
        return {
            "directive": directive,
            "user_message": state["user_message"],
            "context": context_slice_for(Consumer.COACH, view, state.get("session_theory_v2")),
        }

    async def _node_devils_advocate(self, state: TurnState) -> dict[str, Any]:
        """Flow C Phase 2: DevilsAdvocate → challenges the coach output.

        Fan-in point: LangGraph waits for both ``researcher`` and ``coach``
        to complete before executing this node.
        """
        da_input = DevilsAdvocateInput(
            coach_output=state["coach_out"],
            user_facts=state.get("user_facts", {}),
            student_said=_student_said(state),
            active_hypotheses=state.get("active_hypotheses", []),
            intent_packet=state["intent_packet"],
            research_brief=state.get("research_brief"),
        )
        da_out = await self._devils_advocate.run(da_input, user_id=state["user_id"])
        return {
            "da_out": da_out,
            "da_output_dict": da_out.model_dump(mode="json"),
        }

    async def _node_synthesizer(self, state: TurnState) -> dict[str, Any]:
        """Flow C Phase 3a: Synthesizer produces the final deliberation response.

        On retry (``synth_attempt > 0``), receives ``critic_feedback_c``.
        """
        attempt = state.get("synth_attempt", 0)
        # Only pass critic feedback on retry iterations.
        critic_feedback = state.get("critic_feedback_c") if attempt > 0 else None

        synth_input = SynthesizerInput(
            coach_output=state["coach_out"],
            da_output=state["da_out"],
            research_brief=state.get("research_brief"),
            user_facts=state.get("user_facts", {}),
            student_said=_student_said(state),
            active_hypotheses=state.get("active_hypotheses", []),
            intent_packet=state["intent_packet"],
            critic_feedback=critic_feedback,
        )
        synth_out = await self._synthesizer.run(synth_input, user_id=state["user_id"])
        return {
            "synth_out": synth_out,
            "synth_attempt": attempt + 1,
            "synth_output_dict": synth_out.model_dump(mode="json"),
            "chart_specs_list": [c.model_dump(mode="json") for c in synth_out.chart_specs],
        }

    async def _node_critic(self, state: TurnState) -> dict[str, Any]:
        """Flow B/C: Critic evaluates the coach/synthesizer output.

        Populates ``critic_feedback_ab`` (Flow B) or ``critic_feedback_c``
        (Flow C) for the next retry iteration.
        """
        is_flow_c = state.get("is_flow_c", False)
        directive: Directive | None = state.get("directive")

        if directive is not None:
            synth = state.get("synth_out")
            text = synth.response_text if is_flow_c and synth else state["coach_out"].response_text
            pre = run_prechecks(text, ban_advice=directive.voice_constraints.ban_advice_verbs)
            if not pre.passed:
                logger.info("Pre-check rejected %s draft: %s", directive.move, pre.failures)
                key = "critic_feedback_c" if is_flow_c else "critic_feedback_ab"
                return {
                    "critic_verdicts": [
                        {
                            "source": "precheck",
                            "verdict": "reject",
                            "failure_modes": list(pre.failures),
                            "specific_complaints": pre.details,
                            "suggested_fix": pre.feedback,
                        }
                    ],
                    key: pre.feedback,
                }

        if is_flow_c:
            research_brief = state.get("research_brief")
            has_research = research_brief is not None and bool(research_brief.findings)
            critic_input = CriticInput(
                coach_output=state["coach_out"],
                synthesizer_output=state.get("synth_out"),
                da_output=state.get("da_out"),
                user_facts=state.get("user_facts", {}),
                student_said=_student_said(state),
                active_hypotheses=state.get("active_hypotheses", []),
                intent_packet=state["intent_packet"],
                is_flow_c=True,
                has_research=has_research,
                findings=research_brief.findings if research_brief else [],
                move=directive.move if directive else None,
            )
        else:
            critic_input = CriticInput(
                coach_output=state["coach_out"],
                user_facts=state.get("user_facts", {}),
                student_said=_student_said(state),
                active_hypotheses=state.get("active_hypotheses", []),
                intent_packet=state["intent_packet"],
                move=directive.move if directive else None,
            )

        verdict = await self._critic.run(critic_input, user_id=state["user_id"])
        result: dict[str, Any] = {"critic_verdicts": [verdict.model_dump()]}

        if verdict.verdict != "pass":
            feedback = verdict.suggested_fix or "; ".join(verdict.specific_complaints)
            logger.debug("Critic rejected attempt (flow_c=%s): %s", is_flow_c, feedback)
            if is_flow_c:
                result["critic_feedback_c"] = feedback
            else:
                result["critic_feedback_ab"] = feedback

        return result

    async def _node_supervisor(self, state: TurnState) -> dict[str, Any]:
        """Step 6.5: Supervisor — final pre-response safety/correctness check.

        Runs on every flow, including clarification turns.  When arriving from
        ``clarification_reply``, ``coach_out`` may be absent — fall back to
        the ``final_response`` already set in state.
        """
        synth_out: SynthesizedResponse | None = state.get("synth_out")
        coach_out: CoachOutput | None = state.get("coach_out")

        initial_response = (
            synth_out.response_text
            if synth_out is not None and synth_out.response_text
            else (
                coach_out.response_text
                if coach_out is not None
                else state.get("final_response", "")
            )
        )

        final_response, supervisor_event, new_synth_out = await self._apply_supervisor(
            response_text=initial_response,
            user_message=state["user_message"],
            user_facts=state.get("user_facts", {}),
            specific_ask=state["intent_packet"].specific_ask,
            flow=state.get("flow", "B"),
            intent_packet=state["intent_packet"],
            active_hypotheses=state.get("active_hypotheses", []),
            recent_turns=state.get("recent_turns", []),
            user_id=state["user_id"],
            coach_out_obj=coach_out,
            da_out_obj=state.get("da_out"),
            research_brief_obj=state.get("research_brief"),
            coach_v2_fields=self._coach_v2_fields(state),
        )

        result: dict[str, Any] = {
            "final_response": final_response,
            "supervisor_event": supervisor_event,
        }

        if new_synth_out is not None:
            # Supervisor retry produced a new synthesizer output — update state.
            result["synth_out"] = new_synth_out
            result["synth_output_dict"] = new_synth_out.model_dump(mode="json")
            result["chart_specs_list"] = [
                c.model_dump(mode="json") for c in new_synth_out.chart_specs
            ]
        elif (
            state.get("is_flow_c")
            and final_response != initial_response
            and state.get("synth_output_dict")
        ):
            # Warn action changed the response text — keep synth_output_dict in sync.
            existing_dict: dict[str, Any] = state.get("synth_output_dict") or {}
            result["synth_output_dict"] = dict(existing_dict, response_text=final_response)

        return result

    async def _node_persist(self, state: TurnState) -> dict[str, Any]:
        """Step 7: Persist turn; Step 7.5: Persist non-pass Supervisor event."""
        session: Session = state["session"]
        turn_id = await self._episodic.save_turn(
            session_id=session.session_id,
            user_id=state["user_id"],
            user_message=state["user_message"],
            assistant_message=state.get("final_response", ""),
            intent_packet=state["intent_packet"].model_dump(),
            flow_used=state.get("flow", "B"),
            critic_verdicts=self._verdicts_for_persist(state),
            tokens_used=None,
            research_brief_id=state.get("research_brief_id"),
            devils_advocate_output=state.get("da_output_dict"),
            synthesizer_output=state.get("synth_output_dict"),
            chart_specs=state.get("chart_specs_list"),
            deployment_version=get_settings().deployment_version,
        )

        # Supervisor events are persisted after the turn row exists (valid FK).
        supervisor_event: SupervisorEvent | None = state.get("supervisor_event")
        if supervisor_event is not None and supervisor_event.action != "pass":
            await self._save_supervisor_event(turn_id, supervisor_event)

        directive: Directive | None = state.get("directive")
        if directive is not None:
            await self._persist_cognition(state, turn_id, directive)

        return {"turn_id": turn_id}

    @staticmethod
    def _verdicts_for_persist(state: TurnState) -> list[dict[str, Any]] | None:
        """Critic verdicts, plus the v2 producer's pre-check result when there is one."""
        verdicts = list(state.get("critic_verdicts") or [])
        out: ProducerOutput | None = state.get("producer_out")
        if out is not None:
            verdicts.append(
                {
                    "source": "precheck",
                    "verdict": "fail" if out.precheck_failures else "pass",
                    "failure_modes": out.precheck_failures,
                    "retry_count": out.retry_count,
                }
            )
        return verdicts or None

    async def _persist_cognition(
        self, state: TurnState, turn_id: UUID, directive: Directive
    ) -> None:
        """Link cognition rows to the turn, consume the card, schedule the audit."""
        producer = _PRODUCER_FOR_FLOW.get(state.get("flow", "B"), "coach")
        producer_out: ProducerOutput | None = state.get("producer_out")
        production_tokens = (
            (producer_out.tokens_in, producer_out.tokens_out) if producer_out else (0, 0)
        )
        view: UserView | None = state.get("user_view")
        try:
            await self._cognition_repo.link_turn(
                turn_id=turn_id,
                directive_id=state.get("directive_id"),
                user_view_id=state.get("user_view_id"),
                session_theory_id=state.get("session_theory_id"),
                move_used=directive.move,
                producer_used=producer,
                turns_since_checkpoint=state.get("turns_since_checkpoint", 0),
                cognition_tokens=state.get("cognition_tokens", (0, 0)),
                production_tokens=production_tokens,
            )
            if directive.scope.card_id is not None:
                await self._cognition_repo.consume_card(directive.scope.card_id, turn_id)
            if directive.move == "checkpoint":
                theory: SessionTheory | None = state.get("session_theory_v2")
                await self._cognition_repo.save_checkpoint(
                    user_id=state["user_id"],
                    turn_id=turn_id,
                    trigger=directive.rule,
                    snapshot={
                        "user_view": view.model_dump(mode="json") if view else None,
                        "session_theory": theory.model_dump(mode="json") if theory else None,
                    },
                )
        except Exception:
            logger.exception("Failed to link cognition rows to turn %s", turn_id)

        if view is not None and UserModelerAudit.is_due(state.get("turn_index", 0)):
            self._spawn(self._run_audit(state["user_id"], view), name=f"audit-{turn_id}")

    async def _run_audit(self, user_id: UUID, view: UserView) -> None:
        """Background: periodic User Modeler audit."""
        try:
            findings = await self._user_modeler_audit.run(view, user_id=user_id)
            await self._cognition_repo.save_audit(user_id, uuid4(), findings)
        except Exception:
            logger.exception("User Modeler audit failed for user %s", user_id)

    async def drain_background(self, timeout_s: float = 120.0) -> None:
        """Wait for this pipeline's background tasks (Profiler, audits) to finish.

        Used on serverless hosts, where work left running after the response
        may be frozen or killed. Tasks still running after ``timeout_s`` are
        left alone and logged.
        """
        pending = set(self._background_tasks)
        if not pending:
            return
        _, still_running = await asyncio.wait(pending, timeout=timeout_s)
        if still_running:
            logger.warning(
                "%d background task(s) still running after %.0fs: %s",
                len(still_running),
                timeout_s,
                sorted(t.get_name() for t in still_running),
            )

    def _spawn(self, coro: Coroutine[Any, Any, None], *, name: str) -> None:
        """Run ``coro`` in the background, keeping a reference until it finishes."""
        task = asyncio.create_task(coro, name=name)
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

    async def _node_session_update(self, state: TurnState) -> dict[str, Any]:
        """Step 8: Update session theory."""
        session: Session = state["session"]
        intent: IntentPacket = state["intent_packet"]
        await self._episodic.update_session_theory(session.session_id, intent.session_theory)
        return {}

    async def _node_profiler_dispatch(self, state: TurnState) -> dict[str, Any]:
        """Step 9: Queue Profiler as a fire-and-forget background task."""
        turn_id: UUID | None = state.get("turn_id")
        if turn_id is None:
            logger.warning("Profiler dispatch: turn_id is None; skipping profiler.")
            return {}
        task = asyncio.create_task(
            self._profiler.run_and_save(
                user_id=state["user_id"],
                turn_id=turn_id,
                user_message=state["user_message"],
                assistant_message=state.get("final_response", ""),
                existing_facts=state.get("user_facts", {}),
            ),
            name=f"profiler-{turn_id}",
        )
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)
        return {}

    # -------------------------------------------------------------------------
    # Routing functions (conditional edges)
    # -------------------------------------------------------------------------

    def _route_understander(self, state: TurnState) -> str:
        intent: IntentPacket | None = state.get("intent_packet")
        if self._cognition_enabled and intent and intent.topic_level != "none":
            return "explore"
        asked_enough = self._question_turns(state) >= MAX_QUESTION_TURNS
        if (
            intent
            and intent.needs_clarification
            and intent.clarification_question
            and not asked_enough
        ):
            logger.debug("Understander requested clarification.")
            return "clarification_reply"
        return "cognition" if self._cognition_enabled else "orchestrator"

    def _route_orchestrator(self, state: TurnState) -> list[str] | str:
        """Fan-out to researcher + coach for Flow C; single route otherwise."""
        flow = state.get("flow", "B")
        if flow == "onboarding":
            return "onboarding"
        if flow == "elicit":
            return "elicitor"
        if flow == "checkpoint":
            return "checkpointer"
        if flow in ("explore", "meet"):
            return "explorer_research" if self._is_researched(state) else "explorer"
        if flow == "C":
            # Parallel fan-out: researcher and coach run simultaneously.
            # Fan-in at devils_advocate (waits for both edges).
            return ["researcher", "coach"]
        return "coach"  # Flow A or B

    def _is_researched(self, state: TurnState) -> bool:
        scope = self._directive(state).scope
        return scope.topic_level != "none" and (
            scope.needs_facts or LEVEL_RULES[scope.topic_level].researched
        )

    def _route_explorer(self, state: TurnState) -> str:
        return "explorer_critic" if self._is_researched(state) else "supervisor"

    def _route_explorer_critic(self, state: TurnState) -> str:
        verdicts = state.get("critic_verdicts", [])
        passed = not verdicts or verdicts[-1].get("verdict") == "pass"
        if passed or state.get("explorer_attempt", 0) >= _MAX_EXPLORER_ATTEMPTS:
            return "supervisor"
        return "explorer"

    def _route_coach(self, state: TurnState) -> str:
        flow = state.get("flow", "B")
        if flow == "A":
            return "supervisor"
        if flow == "C":
            # Flow C fan-in: coach result joins researcher at devils_advocate.
            return "devils_advocate"
        # Flow B → run Critic.
        return "critic"

    def _route_critic(self, state: TurnState) -> str:
        """Route after Critic: pass → supervisor, retry or exhausted → loop/escalate."""
        is_flow_c = state.get("is_flow_c", False)
        verdicts: list[dict[str, Any]] = state.get("critic_verdicts", [])
        last = verdicts[-1] if verdicts else None

        if is_flow_c:
            if not last or last.get("verdict") == "pass":
                return "supervisor"
            synth_attempt = state.get("synth_attempt", 0)
            if synth_attempt >= _MAX_SYNTH_RETRIES:
                logger.warning(
                    "Flow C Synthesizer retry limit reached; sending to supervisor anyway."
                )
                return "supervisor"
            return "synthesizer"
        else:
            if not last or last.get("verdict") == "pass":
                return "supervisor"
            coach_attempt = state.get("coach_attempt", 0)
            if coach_attempt >= _MAX_COACH_RETRIES:
                return "coach_escalation"
            return "coach"

    def _route_supervisor(self, state: TurnState) -> str:
        """After supervisor: skip persist for clarification turns (already persisted)."""
        if state.get("clarification_only"):
            return END
        return "persist"

    # -------------------------------------------------------------------------
    # Supervisor helpers
    # -------------------------------------------------------------------------

    async def _apply_supervisor(
        self,
        *,
        response_text: str,
        user_message: str,
        user_facts: dict[str, Any],
        specific_ask: str,
        flow: str,
        intent_packet: Any,
        active_hypotheses: list[Any],
        recent_turns: list[Any],
        user_id: UUID | None = None,
        coach_out_obj: Any = None,
        da_out_obj: Any = None,
        research_brief_obj: Any = None,
        coach_v2_fields: dict[str, Any] | None = None,
    ) -> tuple[str, SupervisorEvent, SynthesizedResponse | None]:
        """Run Supervisor check and handle the action.

        Args:
            coach_out_obj: Coach output object for retry (Flow A/B/C).
            da_out_obj: DA output for retry (Flow C only).
            research_brief_obj: Research brief for retry (Flow C only).

        Returns:
            ``(final_response_text, supervisor_event, updated_synth_out | None)``.
            ``updated_synth_out`` is non-None only when the supervisor retry
            produced a new Synthesizer output (Flow C retry path).
        """
        sup_input = SupervisorInput(
            user_message=user_message,
            response_text=response_text,
            user_facts=user_facts,
            specific_ask=specific_ask,
            flow_used=flow,
        )
        event = await self._supervisor.run(sup_input, user_id=user_id)

        if event.action == "pass":
            return response_text, event, None

        if event.action == "block":
            override = event.scripted_override or response_text
            logger.warning("Supervisor BLOCK on flow %s: %s", flow, event.details)
            return override, event, None

        if event.action == "warn":
            logger.info("Supervisor WARN on flow %s: %s", flow, event.details)
            # A question about the student makes no claim that could need checking.
            caveat = "" if flow == "meet" else _SUPERVISOR_CAVEAT
            return response_text + caveat, event, None

        # action == "retry"
        logger.info(
            "Supervisor RETRY on flow %s: %s — re-running agent once.",
            flow,
            event.details,
        )
        retry_response, new_synth_out = await self._supervisor_rerun(
            flow=flow,
            supervisor_feedback=event.details or "Supervisor flagged an issue.",
            intent_packet=intent_packet,
            user_facts=user_facts,
            active_hypotheses=active_hypotheses,
            recent_turns=recent_turns,
            original_response=response_text,
            user_id=user_id,
            coach_out_obj=coach_out_obj,
            da_out_obj=da_out_obj,
            research_brief_obj=research_brief_obj,
            coach_v2_fields=coach_v2_fields,
        )

        # Re-check the retry response.
        retry_event = await self._supervisor.run(
            SupervisorInput(
                user_message=user_message,
                response_text=retry_response,
                user_facts=user_facts,
                specific_ask=specific_ask,
                flow_used=flow,
            ),
            user_id=user_id,
        )
        if retry_event.action == "pass":
            return retry_response, event, new_synth_out

        # Retry still tripped — fall through to warn.
        logger.info(
            "Supervisor retry also tripped (%s); falling through to warn.",
            retry_event.action,
        )
        return retry_response + _SUPERVISOR_CAVEAT, event, new_synth_out

    async def _supervisor_rerun(
        self,
        *,
        flow: str,
        supervisor_feedback: str,
        intent_packet: Any,
        user_facts: dict[str, Any],
        active_hypotheses: list[Any],
        recent_turns: list[Any],
        original_response: str,
        user_id: UUID | None = None,
        coach_out_obj: Any = None,
        da_out_obj: Any = None,
        research_brief_obj: Any = None,
        coach_v2_fields: dict[str, Any] | None = None,
    ) -> tuple[str, SynthesizedResponse | None]:
        """Re-run the appropriate agent once with supervisor feedback.

        Returns:
            ``(response_text, new_synth_out | None)``.
            ``new_synth_out`` is only non-None for Flow C.
        """
        if flow in ("A", "B"):
            retry_out = await self._coach.run(
                CoachInput(
                    intent_packet=intent_packet,
                    user_facts=user_facts,
                    active_hypotheses=active_hypotheses,
                    recent_turns=recent_turns,
                    critic_feedback=supervisor_feedback,
                    **(coach_v2_fields or {}),
                ),
                user_id=user_id,
            )
            return retry_out.response_text, None

        if flow == "C" and coach_out_obj is not None and da_out_obj is not None:
            retry_synth = await self._synthesizer.run(
                SynthesizerInput(
                    coach_output=coach_out_obj,
                    da_output=da_out_obj,
                    research_brief=research_brief_obj,
                    user_facts=user_facts,
                    active_hypotheses=active_hypotheses,
                    intent_packet=intent_packet,
                    critic_feedback=supervisor_feedback,
                ),
                user_id=user_id,
            )
            return retry_synth.response_text, retry_synth

        # Onboarding or state unavailable — no retry.
        return original_response, None

    async def _save_supervisor_event(self, turn_id: UUID, event: SupervisorEvent) -> None:
        """Persist a non-pass SupervisorEvent to the supervisor_events table."""
        if event.action == "pass":
            return
        if event.event_type is None or event.severity is None:
            logger.warning(
                "Supervisor non-pass event missing event_type/severity; skipping persist."
            )
            return
        details_json = json.dumps({"details": event.details}) if event.details else None
        try:
            pool = await get_pool()
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO supervisor_events
                        (turn_id, event_type, severity, details, action_taken)
                    VALUES ($1, $2, $3, $4::jsonb, $5)
                    """,
                    turn_id,
                    event.event_type,
                    event.severity,
                    details_json,
                    event.action,
                )
        except Exception:
            logger.exception("Failed to persist supervisor_event for turn %s", turn_id)

    # -------------------------------------------------------------------------
    # Helpers
    # -------------------------------------------------------------------------

    def _get_researcher(self) -> Researcher:
        """Return the shared Researcher, creating it lazily on first call."""
        if self._researcher is None:
            from career_coach.web.factory import get_client  # deferred: reads Tavily key

            self._researcher = Researcher(
                factory=self._factory,
                web_client=get_client("researcher"),
            )
        return self._researcher

    async def _get_or_create_session(self, user_id: UUID, session_id: UUID | None) -> Session:
        if session_id is not None:
            session = await self._episodic.get_session(session_id)
            if session is not None:
                return session
        return await self._episodic.create_session(user_id)
