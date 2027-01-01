"""Replay logged conversations through v2 cognition and print the Directives.

This is the Milestone A gate (TASKS_v2_milestone_a.md): before tuning any
producer, check that the Navigator picks sensible moves on real transcripts.

The script only reads. Its database connection is opened with
``default_transaction_read_only=on``, and agent-call logging is switched
off so nothing is written to ``agent_calls``. LLM calls do cost tokens:
about two per replayed turn on the utility model.

Usage
-----
Replay the 10 most recent non-test sessions with at least 3 turns:
    uv run python scripts/replay_cognition.py --dsn "postgresql://..."

One session, or every session of one user:
    uv run python scripts/replay_cognition.py --session <session_id> --dsn "..."
    uv run python scripts/replay_cognition.py --user <user_id> --dsn "..."

Also save every row as JSON:
    uv run python scripts/replay_cognition.py --dsn "..." --json replay.json

Needs ``HUGGINGFACE_API_TOKEN`` (or whichever provider ``config/models.yaml``
names for the cognition agents). ``--dsn`` falls back to ``SUPABASE_DB_URL``.

Completeness codes, in priority order (driver, path belief, values,
interests, strengths, constraints, alternatives): ``-`` not probed,
``p`` partial, ``S`` sufficient, ``!`` contradictory.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "src"))

import asyncpg  # noqa: E402

from career_coach.agents.base import Agent  # noqa: E402
from career_coach.cognition.replay import (  # noqa: E402
    CognitionReplayer,
    LoggedFact,
    LoggedTurn,
    ReplayRow,
)
from career_coach.config import get_settings  # noqa: E402
from career_coach.evals.spend import cap_spending  # noqa: E402
from career_coach.llm.factory import LLMFactory  # noqa: E402


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--dsn", help="Postgres URL (defaults to SUPABASE_DB_URL).")
    p.add_argument("--session", type=UUID, help="Replay one session.")
    p.add_argument("--user", type=UUID, help="Replay every session of one user.")
    p.add_argument("--limit", type=int, default=10, help="Max sessions (default 10).")
    p.add_argument("--min-turns", type=int, default=3, help="Skip shorter sessions.")
    p.add_argument("--include-test-users", action="store_true")
    p.add_argument("--json", type=Path, help="Write all rows to this JSON file.")
    return p.parse_args()


async def _connect(dsn: str) -> asyncpg.Connection:
    ssl = "require" if "supabase" in dsn or "sslmode=require" in dsn else None
    conn: asyncpg.Connection = await asyncpg.connect(
        dsn,
        ssl=ssl,
        statement_cache_size=0,
        server_settings={"default_transaction_read_only": "on"},
    )
    for typ in ("json", "jsonb"):
        await conn.set_type_codec(typ, encoder=json.dumps, decoder=json.loads, schema="pg_catalog")
    return conn


async def _sessions(conn: asyncpg.Connection, args: argparse.Namespace) -> list[asyncpg.Record]:
    if args.session:
        return list(
            await conn.fetch(
                "SELECT session_id, user_id FROM sessions WHERE session_id = $1", args.session
            )
        )
    return list(
        await conn.fetch(
            """
            SELECT s.session_id, s.user_id
            FROM sessions s
            JOIN users u ON u.user_id = s.user_id
            JOIN turns t ON t.session_id = s.session_id
            WHERE ($1::uuid IS NULL OR s.user_id = $1)
              AND ($2 OR NOT u.is_test)
            GROUP BY s.session_id, s.user_id, s.started_at
            HAVING count(t.turn_id) >= $3
            ORDER BY s.started_at DESC
            LIMIT $4
            """,
            args.user,
            args.include_test_users,
            args.min_turns,
            args.limit,
        )
    )


async def _load(
    conn: asyncpg.Connection, session_id: UUID, user_id: UUID
) -> tuple[list[LoggedTurn], list[LoggedFact]]:
    turns = await conn.fetch(
        """
        SELECT turn_id, turn_index, user_message, assistant_message, intent_packet,
               flow_used, created_at
        FROM turns WHERE session_id = $1 AND user_message IS NOT NULL
        ORDER BY turn_index
        """,
        session_id,
    )
    facts = await conn.fetch(
        "SELECT key, value, created_at FROM structured_facts WHERE user_id = $1", user_id
    )
    return (
        [LoggedTurn.model_validate(dict(r)) for r in turns],
        [LoggedFact.model_validate(dict(r)) for r in facts],
    )


def _short(text: str, n: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1] + "…"


def _print_session(session_id: UUID, rows: list[ReplayRow]) -> None:
    print(f"\n=== session {session_id} ({len(rows)} turns) ===")
    print(f"{'#':>3}  {'v1':<11} {'move':<19} {'rule':<17} {'compl.':<8} {'conf':>4}  user")
    for r in rows:
        print(
            f"{r.turn_index:>3}  {(r.v1_flow or '-'):<11} {r.move:<19} {r.rule:<17} "
            f"{r.completeness:<8} {r.theory_confidence:>4.1f}  {_short(r.user_message, 60)}"
        )
        if r.dimension or r.carried:
            print(f"{'':>5}probe={r.dimension or '-'}  carry={_short('; '.join(r.carried), 80)}")
        for c in r.new_contradictions:
            print(f"{'':>5}contradiction: {_short(c, 90)}")
        if r.fallback_reason:
            print(f"{'':>5}FALLBACK: {r.fallback_reason}")


def _print_summary(all_rows: list[ReplayRow]) -> None:
    moves = Counter(r.move for r in all_rows)
    rules = Counter(r.rule for r in all_rows)
    fallbacks = sum(1 for r in all_rows if r.fallback_reason)
    print(f"\n=== {len(all_rows)} turns replayed ===")
    print("moves: " + ", ".join(f"{k}={v}" for k, v in moves.most_common()))
    print("rules: " + ", ".join(f"{k}={v}" for k, v in rules.most_common()))
    print(f"fallbacks: {fallbacks}")


async def main() -> None:
    """Entry point."""
    args = _parse_args()
    dsn = args.dsn or get_settings().supabase_db_url
    # Read-only replay: never write agent_calls rows.
    Agent.log_call = AsyncMock()  # type: ignore[method-assign]

    conn = await _connect(dsn)
    try:
        sessions = await _sessions(conn, args)
        if not sessions:
            print("No matching sessions.")
            return
        replayer = CognitionReplayer(LLMFactory())
        out: dict[str, list[dict[str, Any]]] = {}
        all_rows: list[ReplayRow] = []
        for s in sessions:
            turns, facts = await _load(conn, s["session_id"], s["user_id"])
            rows = await replayer.replay(turns, facts)
            _print_session(s["session_id"], rows)
            all_rows += rows
            out[str(s["session_id"])] = [r.model_dump(mode="json") for r in rows]
        _print_summary(all_rows)
        if args.json:
            args.json.write_text(json.dumps(out, indent=2, ensure_ascii=False))
            print(f"wrote {args.json}")
    finally:
        await conn.close()


if __name__ == "__main__":
    cap_spending()
    asyncio.run(main())
