"""Persistence for the v2 cognition layer (migration 008).

Everything is stored as full JSONB snapshots (SPEC_v2 principle 10). The
pool's JSONB codec handles ``dict``/``list`` encoding, so payloads are passed
through ``model_dump(mode="json")``.
"""

from __future__ import annotations

from typing import Any, cast
from uuid import UUID

from career_coach.db import get_pool
from career_coach.models.cognition import (
    AuditFinding,
    OpenQuestion,
    ReExaminationCard,
    SessionTheory,
    UserView,
)
from career_coach.models.directive import Directive, Mode


class CognitionRepo:
    """Reads and writes cognition state. Stateless; share one instance."""

    async def save_user_view(self, user_id: UUID, view: UserView) -> UUID:
        """Insert a full UserView snapshot (turn linked later)."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchval(
                """
                INSERT INTO user_views
                    (user_id, completeness, user_state, open_questions_queue,
                     contradictions, recent_corrections, facts_snapshot, hypotheses_snapshot)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8)
                RETURNING user_view_id
                """,
                user_id,
                view.completeness.model_dump(mode="json"),
                view.user_state.model_dump(mode="json"),
                [q.model_dump(mode="json") for q in view.open_questions_queue],
                [c.model_dump(mode="json") for c in view.contradictions],
                [c.model_dump(mode="json") for c in view.recent_corrections],
                view.facts,
                [h.model_dump(mode="json") for h in view.hypotheses],
            )
        return cast(UUID, row)

    async def latest_user_view(self, user_id: UUID) -> UserView | None:
        """Most recent UserView snapshot for ``user_id``, or ``None``."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT completeness, user_state, open_questions_queue, contradictions,
                       recent_corrections, facts_snapshot, hypotheses_snapshot
                FROM user_views WHERE user_id = $1
                ORDER BY created_at DESC LIMIT 1
                """,
                user_id,
            )
        if row is None:
            return None
        return UserView.model_validate(
            {
                "completeness": row["completeness"],
                "user_state": row["user_state"] or {},
                "open_questions_queue": row["open_questions_queue"] or [],
                "contradictions": row["contradictions"] or [],
                "recent_corrections": row["recent_corrections"] or [],
                "facts": row["facts_snapshot"] or {},
                "hypotheses": row["hypotheses_snapshot"] or [],
            }
        )

    async def save_session_theory(self, session_id: UUID, theory: SessionTheory) -> UUID:
        """Insert a SessionTheory snapshot for ``session_id``."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchval(
                """
                INSERT INTO session_theories (session_id, theory)
                VALUES ($1, $2) RETURNING session_theory_id
                """,
                session_id,
                theory.model_dump(mode="json"),
            )
        return cast(UUID, row)

    async def latest_session_theory(self, session_id: UUID) -> SessionTheory | None:
        """Most recent SessionTheory for ``session_id``, or ``None``."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchval(
                """
                SELECT theory FROM session_theories WHERE session_id = $1
                ORDER BY created_at DESC LIMIT 1
                """,
                session_id,
            )
        return None if row is None else SessionTheory.model_validate(row)

    async def save_directive(self, user_id: UUID, directive: Directive) -> UUID:
        """Insert a Directive (turn linked later via :meth:`link_turn`)."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchval(
                """
                INSERT INTO directives
                    (user_id, mode, move, scope, voice_constraints, open_questions_to_carry,
                     rationale, confidence, fallback_reason)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                RETURNING directive_id
                """,
                user_id,
                directive.mode,
                directive.move,
                directive.scope.model_dump(mode="json"),
                directive.voice_constraints.model_dump(mode="json"),
                list(directive.open_questions_to_carry),
                f"[{directive.rule}] {directive.rationale}",
                directive.confidence,
                directive.fallback_reason,
            )
        return cast(UUID, row)

    async def link_turn(
        self,
        *,
        turn_id: UUID,
        directive_id: UUID | None,
        user_view_id: UUID | None,
        session_theory_id: UUID | None,
        move_used: str,
        producer_used: str,
        turns_since_checkpoint: int,
        cognition_tokens: tuple[int, int],
        production_tokens: tuple[int, int],
    ) -> None:
        """Attach cognition rows to the persisted turn and fill v2 turn columns."""
        pool = await get_pool()
        async with pool.acquire() as conn, conn.transaction():
            if directive_id is not None:
                await conn.execute(
                    "UPDATE directives SET turn_id = $1 WHERE directive_id = $2",
                    turn_id,
                    directive_id,
                )
            if user_view_id is not None:
                await conn.execute(
                    "UPDATE user_views SET turn_id = $1 WHERE user_view_id = $2",
                    turn_id,
                    user_view_id,
                )
            if session_theory_id is not None:
                await conn.execute(
                    "UPDATE session_theories SET turn_id = $1 WHERE session_theory_id = $2",
                    turn_id,
                    session_theory_id,
                )
            await conn.execute(
                """
                UPDATE turns SET
                    directive_id = $2, move_used = $3, producer_used = $4,
                    turns_since_checkpoint = $5,
                    cognition_tokens_in = $6, cognition_tokens_out = $7,
                    production_tokens_in = $8, production_tokens_out = $9
                WHERE turn_id = $1
                """,
                turn_id,
                directive_id,
                move_used,
                producer_used,
                turns_since_checkpoint,
                cognition_tokens[0],
                cognition_tokens[1],
                production_tokens[0],
                production_tokens[1],
            )

    async def turns_since_checkpoint(self, session_id: UUID) -> tuple[int, bool]:
        """Return ``(turns since the last checkpoint, whether one exists)``.

        Counts this session's turns after its most recent checkpoint, or all
        of its turns when there has been none.
        """
        pool = await get_pool()
        async with pool.acquire() as conn:
            last_cp_index = await conn.fetchval(
                """
                SELECT max(turn_index) FROM turns
                WHERE session_id = $1 AND move_used = 'checkpoint'
                """,
                session_id,
            )
            total = await conn.fetchval(
                "SELECT count(*) FROM turns WHERE session_id = $1", session_id
            )
            if last_cp_index is None:
                return int(total or 0), False
            since = await conn.fetchval(
                "SELECT count(*) FROM turns WHERE session_id = $1 AND turn_index > $2",
                session_id,
                last_cp_index,
            )
        return int(since or 0), True

    async def save_checkpoint(
        self, *, user_id: UUID, turn_id: UUID, trigger: str, snapshot: dict[str, Any]
    ) -> UUID:
        """Persist a checkpoint shown to the user."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchval(
                """
                INSERT INTO checkpoints (user_id, turn_id, trigger, user_model_snapshot)
                VALUES ($1, $2, $3, $4) RETURNING checkpoint_id
                """,
                user_id,
                turn_id,
                trigger,
                snapshot,
            )
        return cast(UUID, row)

    async def record_checkpoint_response(self, user_id: UUID, user_response: str) -> None:
        """Store the user's reply on their latest unanswered checkpoint."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                UPDATE checkpoints SET user_response = $2
                WHERE checkpoint_id = (
                    SELECT checkpoint_id FROM checkpoints
                    WHERE user_id = $1 AND user_response IS NULL
                    ORDER BY created_at DESC LIMIT 1
                )
                """,
                user_id,
                user_response,
            )

    async def save_card(self, card: ReExaminationCard) -> UUID:
        """Persist a re-examination card from reactive User Modeler maintenance."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchval(
                """
                INSERT INTO re_examination_cards
                    (user_id, triggered_by_turn, contradiction_summary,
                     target_hypothesis_id, target_fact_key, suggested_question)
                VALUES ($1, $2, $3, $4, $5, $6) RETURNING card_id
                """,
                card.user_id,
                card.triggered_by_turn,
                card.contradiction_summary,
                card.target_hypothesis_id,
                card.target_fact_key,
                card.suggested_question,
            )
        return cast(UUID, row)

    async def save_audit(self, user_id: UUID, run_id: UUID, findings: list[AuditFinding]) -> None:
        """Persist one periodic audit run."""
        if not findings:
            return
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.executemany(
                """
                INSERT INTO audit_findings
                    (user_id, audit_run_id, dimension, priority, suggested_question)
                VALUES ($1, $2, $3, $4, $5)
                """,
                [
                    (user_id, run_id, f.dimension, f.priority, f.suggested_question)
                    for f in findings
                ],
            )

    async def open_questions(self, user_id: UUID) -> list[OpenQuestion]:
        """Unconsumed re-examination cards and audit findings, as OpenQuestions."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            cards = await conn.fetch(
                """
                SELECT card_id, suggested_question FROM re_examination_cards
                WHERE user_id = $1 AND consumed_by_turn IS NULL
                ORDER BY created_at
                """,
                user_id,
            )
            findings = await conn.fetch(
                """
                SELECT dimension, priority, suggested_question FROM audit_findings
                WHERE user_id = $1 AND consumed_by_turn IS NULL
                  AND suggested_question IS NOT NULL
                ORDER BY priority, created_at
                LIMIT 10
                """,
                user_id,
            )
        questions = [
            OpenQuestion(
                question=r["suggested_question"],
                priority=1,
                source="reactive",
                card_id=r["card_id"],
            )
            for r in cards
        ]
        questions += [
            OpenQuestion.model_validate(
                {
                    "question": r["suggested_question"],
                    "dimension": r["dimension"],
                    "priority": max(1, min(10, r["priority"] or 5)),
                    "source": "audit",
                }
            )
            for r in findings
        ]
        return questions

    async def consume_card(self, card_id: UUID, turn_id: UUID) -> None:
        """Mark a re-examination card as asked."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE re_examination_cards SET consumed_by_turn = $2 WHERE card_id = $1",
                card_id,
                turn_id,
            )

    async def get_session_mode(self, session_id: UUID) -> Mode:
        """The session's interaction mode (``coach`` by default)."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            mode = await conn.fetchval(
                "SELECT mode FROM sessions WHERE session_id = $1", session_id
            )
        return "researcher" if mode == "researcher" else "coach"

    async def set_session_mode(self, session_id: UUID, mode: Mode) -> None:
        """Switch the session between Coach and Researcher mode."""
        pool = await get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                "UPDATE sessions SET mode = $2 WHERE session_id = $1", session_id, mode
            )
