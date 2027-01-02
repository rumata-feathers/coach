#!/usr/bin/env python
"""Record the chats of the invented people with the real system (docs/atlas.md).

    uv run python scripts/record_people.py --version v5            # answer only new messages
    uv run python scripts/record_people.py --version v5.1 --again  # start every chat over

Needs the local database, and counts towards the day's test budget.
"""

from __future__ import annotations

import argparse
import asyncio
from uuid import UUID

from career_coach.atlas.people import (
    FOLDER,
    Person,
    RecordedTurn,
    Recording,
    open_copy,
    people,
    recording,
)
from career_coach.atlas.pipeline import AtlasPipeline
from career_coach.db import close_pool, get_pool
from career_coach.evals.runner import require_local_db
from career_coach.evals.spend import cap_spending
from career_coach.llm.factory import LLMFactory


async def _record(person: Person, version: str, factory: LLMFactory, *, again: bool) -> None:
    file = FOLDER / f"{person.id}.json"
    if again or not file.exists():
        file.write_text(Recording(version=version).model_dump_json())
    done = len(recording(person.id).turns)
    user_id = await open_copy(person.id)
    pool = await get_pool()
    session_id = await pool.fetchval("SELECT session_id FROM sessions WHERE user_id = $1", user_id)
    for message in person.messages[done:]:
        result = await AtlasPipeline(factory).process_turn(user_id, message, session_id)
        print(f"\n## {person.name}: {message}\n\n{result.response}\n")
        for b in result.portrait["branches"].values():
            print(f"   {b['fit']} {b['name']} [{b['parent']}]")
        file.write_text((await _saved(version, session_id)).model_dump_json(indent=1) + "\n")


async def _saved(version: str, session_id: UUID) -> Recording:
    pool = await get_pool()
    rows = await pool.fetch(
        """
        SELECT user_message, assistant_message, intent_packet FROM turns
        WHERE session_id = $1 ORDER BY turn_index
        """,
        session_id,
    )
    turns = [
        RecordedTurn(student=r[0], mentor=r[1], packet={k: v for k, v in r[2].items()})
        for r in rows
    ]
    # Only the newest map is ever read.
    for turn in turns[:-1]:
        turn.packet.pop("map", None)
        turn.packet.pop("whisper", None)
    return Recording(version=version, turns=turns)


async def _main(args: argparse.Namespace) -> None:
    require_local_db()
    book = cap_spending()
    before, factory = book.spent(), LLMFactory()
    chosen = [p for p in people().values() if not args.only or p.id in args.only]
    try:
        await asyncio.gather(*(_record(p, args.version, factory, again=args.again) for p in chosen))
    finally:
        await close_pool()
        print(f"spent ${book.spent() - before:.3f}, ${book.spent():.2f} today")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", required=True, help="version of the map, such as v5")
    parser.add_argument("--only", nargs="*", help="ids from config/people/people.yaml")
    parser.add_argument("--again", action="store_true", help="drop what was recorded before")
    asyncio.run(_main(parser.parse_args()))
