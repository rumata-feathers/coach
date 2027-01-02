#!/usr/bin/env python
"""Record the chats of the invented people with the real system (docs/atlas.md).

    uv run python scripts/record_people.py --version v5.3          # answer only new messages
    uv run python scripts/record_people.py --version v5.3 --again  # start every chat over

``--version`` names the folder and must be the version of the code you run, except ``v2``: the
old coach is still here, and is recorded with it.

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
    Suggestion,
    copy_of,
    people,
)
from career_coach.atlas.pipeline import AtlasPipeline
from career_coach.db import close_pool, get_pool
from career_coach.evals.runner import require_local_db
from career_coach.evals.spend import cap_spending
from career_coach.llm.factory import LLMFactory
from career_coach.pipeline.turn import TurnPipeline


async def _record(person: Person, version: str, factory: LLMFactory, *, again: bool) -> None:
    file = FOLDER / version / f"{person.id}.json"
    file.parent.mkdir(exist_ok=True)
    chat = Recording(version=version)
    if file.exists() and not again:
        chat = Recording.model_validate_json(file.read_text())
    user_id = await copy_of(person, chat)
    pool = await get_pool()
    session_id = await pool.fetchval("SELECT session_id FROM sessions WHERE user_id = $1", user_id)
    options = chat.options
    for message in person.messages[len(chat.turns) :]:
        if version == "v2":
            old = await TurnPipeline(factory).process_turn(user_id, message, session_id)
            print(f"\n## {person.name}: {message}\n\n{old.response}\n")
            if old.more:  # a list of work, and not answers to tap
                new = [Suggestion(name=o["name"], why=o["line"]) for o in old.options]
                options = [*new, *(o for o in options if o.name not in {n.name for n in new})]
        else:
            result = await AtlasPipeline(factory).process_turn(user_id, message, session_id)
            print(f"\n## {person.name}: {message}\n\n{result.response}\n")
        saved = await _saved(version, session_id)
        saved.options = options
        file.write_text(saved.model_dump_json(indent=1) + "\n")


async def _saved(version: str, session_id: UUID) -> Recording:
    pool = await get_pool()
    rows = await pool.fetch(
        """
        SELECT user_message, assistant_message, intent_packet FROM turns
        WHERE session_id = $1 ORDER BY turn_index
        """,
        session_id,
    )
    turns = [RecordedTurn(student=r[0], mentor=r[1], packet=dict(r[2] or {})) for r in rows]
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
    parser.add_argument("--version", required=True, help="version of the coach, such as v5.3")
    parser.add_argument("--only", nargs="*", help="ids from config/people/people.yaml")
    parser.add_argument("--again", action="store_true", help="drop what was recorded before")
    asyncio.run(_main(parser.parse_args()))
