"""Run simulated conversations through the real pipeline and score them.

Only ever runs against a local database: a simulated student must never write
to production.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from statistics import mean
from typing import Literal
from uuid import UUID

from career_coach.config import get_settings
from career_coach.db import get_pool, is_local_dsn
from career_coach.evals.agents import ConversationJudge, EvalAgentError, SimulatedStudent
from career_coach.evals.models import (
    SCORE_NAMES,
    AgentUsage,
    Exchange,
    JudgeInput,
    Judgement,
    Persona,
    PersonaRun,
    StudentInput,
)
from career_coach.evals.plain import PlainChatPipeline
from career_coach.llm.factory import LLMFactory
from career_coach.pipeline.mentor import MentorPipeline
from career_coach.pipeline.progress import ProgressEvent
from career_coach.pipeline.turn import TurnPipeline

logger = logging.getLogger("career_coach.evals")

Partner = Literal["coach", "mentor", "plain"]
PARTNERS: dict[Partner, type[TurnPipeline] | type[MentorPipeline] | type[PlainChatPipeline]] = {
    "coach": TurnPipeline,
    "mentor": MentorPipeline,
    "plain": PlainChatPipeline,
}
EVAL_AGENTS = ("sim_student", "sim_judge")

_USAGE_SQL = """
SELECT agent_name, model_used, count(*) AS calls,
       coalesce(sum(tokens_in), 0) AS tokens_in,
       coalesce(sum(tokens_out), 0) AS tokens_out,
       coalesce(avg(latency_ms), 0) / 1000.0 AS mean_latency_s,
       coalesce(sum(retry_count), 0) AS retries,
       count(fallback_reason) AS fallbacks
FROM agent_calls WHERE user_id = $1
GROUP BY agent_name, model_used ORDER BY agent_name
"""

_TURN_SQL = "SELECT move_used, critic_verdicts FROM turns WHERE turn_id = $1"


def require_local_db() -> None:
    """Refuse to run against anything but a local database."""
    if not is_local_dsn(get_settings().supabase_db_url):
        raise RuntimeError("Simulations only run on a local database; SUPABASE_DB_URL is remote.")


async def run_persona(
    persona: Persona, factory: LLMFactory, *, turns: int, judges: int, partner: Partner = "coach"
) -> PersonaRun:
    """Hold one simulated conversation, then have it judged ``judges`` times.

    A pipeline crash ends the conversation and is recorded on the exchange: it
    is a finding, not a reason to lose the run.
    """
    require_local_db()
    pool = await get_pool()
    user_id: UUID = await pool.fetchval(
        "INSERT INTO users (display_name, is_test) VALUES ($1, TRUE) RETURNING user_id",
        persona.name,
    )
    pipeline = PARTNERS[partner](factory)
    student = SimulatedStudent(factory)
    exchanges: list[Exchange] = []
    session_id: UUID | None = None
    message = persona.opening
    for i in range(turns):
        if i:
            reply = await student.run(
                StudentInput(persona=persona, exchanges=exchanges), user_id=user_id
            )
            message = reply.message
        events: list[ProgressEvent] = []
        t0 = time.perf_counter()
        try:
            result = await pipeline.process_turn(user_id, message, session_id, events.append)
        except Exception as exc:
            logger.exception("Pipeline crashed for persona %s on turn %d", persona.id, i)
            exchanges.append(
                Exchange(
                    student=message,
                    coach="",
                    latency_s=time.perf_counter() - t0,
                    error=f"{type(exc).__name__}: {exc}"[:500],
                )
            )
            break
        latency = time.perf_counter() - t0
        session_id = result.session_id
        row = await pool.fetchrow(_TURN_SQL, result.turn_id)
        verdicts = (row["critic_verdicts"] if row else None) or []
        exchanges.append(
            Exchange(
                student=message,
                coach=result.response,
                latency_s=latency,
                move="clarification" if result.clarification_only else row and row["move_used"],
                rule=_rule_from(events),
                sources=[str(c.get("url") or c.get("kb_path")) for c in result.citations],
                critic_rejects=sum(1 for v in verdicts if v.get("verdict") != "pass"),
            )
        )
        await pipeline.drain_background()

    judge = ConversationJudge(factory)
    judgements = await _judge(judge, JudgeInput(persona=persona, exchanges=exchanges), judges)
    rows = await pool.fetch(_USAGE_SQL, user_id)
    usage = [
        AgentUsage(
            agent=r["agent_name"],
            model=r["model_used"],
            calls=r["calls"],
            tokens_in=r["tokens_in"],
            tokens_out=r["tokens_out"],
            mean_latency_s=float(r["mean_latency_s"]),
            retries=r["retries"],
            fallbacks=r["fallbacks"],
        )
        for r in rows
    ]
    return PersonaRun(
        persona_id=persona.id, exchanges=exchanges, judgements=judgements, usage=usage
    )


def _rule_from(events: list[ProgressEvent]) -> str | None:
    """The Navigator rule that fired, read from the turn's progress events."""
    for e in reversed(events):
        if e.step == "navigator" and e.detail:
            return str(e.detail["rule"])
    return None


async def _judge(judge: ConversationJudge, data: JudgeInput, n: int) -> list[Judgement]:
    """Judge ``n`` times in parallel, keeping the ones that worked."""
    results = await asyncio.gather(*(judge.run(data) for _ in range(n)), return_exceptions=True)
    good: list[Judgement] = []
    for r in results:
        if isinstance(r, Judgement):
            good.append(r)
        elif isinstance(r, EvalAgentError):
            logger.warning("Judge failed: %s", r)
        else:
            raise r
    return good


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile; 0 for an empty list."""
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, round(q * len(ordered) + 0.5) - 1))]


def cost_usd(usage: list[AgentUsage], prices: dict[str, dict[str, float]]) -> float:
    """Estimated spend. Raises ``KeyError`` for a model without a price."""
    total = 0.0
    for u in usage:
        if u.model is None or not (u.tokens_in or u.tokens_out):
            continue
        p = prices[u.model]
        total += (u.tokens_in * p["input"] + u.tokens_out * p["output"]) / 1_000_000
    return total


def summarise(
    runs: list[PersonaRun], prices: dict[str, dict[str, float]]
) -> dict[str, float | int]:
    """Collapse a set of runs into the headline numbers tracked over time."""
    exchanges = [e for r in runs for e in r.exchanges]
    latencies = [e.latency_s for e in exchanges if e.error is None]
    judged = [r for r in runs if r.judgements]
    coach = [u for r in runs for u in r.usage if u.agent not in EVAL_AGENTS]
    summary: dict[str, float | int] = {
        "conversations": len(runs),
        "judged": len(judged),
        "turns": len(exchanges),
        "crashes": sum(e.error is not None for e in exchanges),
        "critic_rejects": sum(e.critic_rejects for e in exchanges),
        "fallbacks": sum(u.fallbacks for u in coach),
        "retries": sum(u.retries for u in coach),
        "latency_p50_s": round(percentile(latencies, 0.5), 1),
        "latency_max_s": round(max(latencies, default=0.0), 1),
        "words_p50": percentile(
            [float(len(e.coach.split())) for e in exchanges if e.error is None], 0.5
        ),
    }
    for name in SCORE_NAMES:
        # Average within a conversation first so each persona weighs the same.
        per_run = [mean(getattr(j, name) for j in r.judgements) for r in judged]
        summary[name] = round(mean(per_run), 2) if per_run else 0.0
    summary["score"] = (
        round(mean(mean(j.mean for j in r.judgements) for r in judged), 2) if judged else 0.0
    )
    summary["coach_cost_per_turn_usd"] = round(cost_usd(coach, prices) / max(1, len(exchanges)), 5)
    return summary


def render_markdown(runs: list[PersonaRun], summary: dict[str, float | int], label: str) -> str:
    """Render the full run, transcripts included, for reading."""
    lines = [f"# Simulation: {label}", "", "```json", json.dumps(summary, indent=2), "```"]
    for r in runs:
        lines += ["", f"## {r.persona_id}"]
        for i, e in enumerate(r.exchanges):
            meta = f"{e.move}/{e.rule}, {e.latency_s:.0f}s, critic rejects {e.critic_rejects}"
            lines += ["", f"**Student:** {e.student}", "", f"**Coach** ({meta}): {e.coach}"]
            if e.error:
                lines += ["", f"**CRASH on turn {i}:** {e.error}"]
        for j in r.judgements:
            scores = ", ".join(f"{n} {getattr(j, n)}" for n in SCORE_NAMES)
            lines += ["", f"- Judge: {scores}"]
            lines += [f"  - Worst: {j.worst_moment}", f"  - Fix: {j.most_important_fix}"]
        lines += ["", "| agent | calls | in | out | mean s | retries | fallbacks |"]
        lines += ["|---|---|---|---|---|---|---|"]
        lines += [
            f"| {u.agent} | {u.calls} | {u.tokens_in} | {u.tokens_out} "
            f"| {u.mean_latency_s:.1f} | {u.retries} | {u.fallbacks} |"
            for u in r.usage
        ]
    return "\n".join(lines) + "\n"
