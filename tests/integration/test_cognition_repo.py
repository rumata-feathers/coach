"""Round-trip tests for :class:`CognitionRepo` against a real Postgres (migration 008)."""

from __future__ import annotations

from uuid import UUID, uuid4

import pytest

from career_coach.cognition.repo import CognitionRepo
from career_coach.db import get_pool
from career_coach.memory.episodic import EpisodicRepo
from career_coach.models.cognition import (
    AuditFinding,
    CompletenessVector,
    Coverage,
    ReExaminationCard,
    SessionTheory,
    UserView,
)
from career_coach.models.directive import Directive, DirectiveScope
from career_coach.models.user_model import Hypothesis

pytestmark = pytest.mark.asyncio


async def _make_user() -> UUID:
    pool = await get_pool()
    async with pool.acquire() as conn:
        uid: UUID = await conn.fetchval(
            "INSERT INTO users (display_name, is_test) VALUES ('cog', TRUE) RETURNING user_id"
        )
    return uid


async def test_user_view_round_trip(migrated_db: str) -> None:
    repo = CognitionRepo()
    uid = await _make_user()
    view = UserView(
        facts={"age": 20},
        hypotheses=[Hypothesis(hypothesis_id=uuid4(), statement="s", confidence=0.6)],
        completeness=CompletenessVector(todays_driver=Coverage(state="partial", notes="exam")),
    )
    await repo.save_user_view(uid, view)
    assert await repo.latest_user_view(uid) == view


async def test_directive_turn_link_and_checkpoint_count(migrated_db: str) -> None:
    repo = CognitionRepo()
    episodic = EpisodicRepo()
    uid = await _make_user()
    session = await episodic.create_session(uid)
    assert await repo.get_session_mode(session.session_id) == "coach"
    await repo.set_session_mode(session.session_id, "researcher")
    assert await repo.get_session_mode(session.session_id) == "researcher"

    theory_id = await repo.save_session_theory(session.session_id, SessionTheory(confidence=0.7))
    assert (await repo.latest_session_theory(session.session_id)) == SessionTheory(confidence=0.7)

    directive = Directive(
        move="checkpoint",
        scope=DirectiveScope(primary_question="check"),
        rationale="r",
        rule="R1_checkpoint",
    )
    did = await repo.save_directive(uid, directive)
    turn_id = await episodic.save_turn(
        session_id=session.session_id,
        user_id=uid,
        user_message="hi",
        assistant_message="hello",
        intent_packet=None,
        flow_used="v2",
        critic_verdicts=None,
        tokens_used=None,
    )
    await repo.link_turn(
        turn_id=turn_id,
        directive_id=did,
        user_view_id=None,
        session_theory_id=theory_id,
        move_used="checkpoint",
        producer_used="checkpointer",
        turns_since_checkpoint=0,
        cognition_tokens=(10, 5),
        production_tokens=(20, 8),
    )
    await episodic.save_turn(
        session_id=session.session_id,
        user_id=uid,
        user_message="next",
        assistant_message="ok",
        intent_packet=None,
        flow_used="v2",
        critic_verdicts=None,
        tokens_used=None,
    )
    assert await repo.turns_since_checkpoint(session.session_id) == (1, True)

    await repo.save_checkpoint(user_id=uid, turn_id=turn_id, trigger="fallback", snapshot={})
    await repo.record_checkpoint_response(uid, "mostly right")
    pool = await get_pool()
    async with pool.acquire() as conn:
        assert (
            await conn.fetchval("SELECT user_response FROM checkpoints WHERE turn_id = $1", turn_id)
            == "mostly right"
        )


async def test_open_questions_from_cards_and_audit(migrated_db: str) -> None:
    repo = CognitionRepo()
    uid = await _make_user()
    card_id = await repo.save_card(
        ReExaminationCard(user_id=uid, contradiction_summary="c", suggested_question="card?")
    )
    await repo.save_audit(
        uid,
        uuid4(),
        [AuditFinding(dimension="values_articulated", priority=3, suggested_question="audit?")],
    )
    qs = await repo.open_questions(uid)
    assert [(q.source, q.question) for q in qs] == [("reactive", "card?"), ("audit", "audit?")]
    assert qs[0].card_id == card_id
