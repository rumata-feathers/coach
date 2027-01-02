#!/usr/bin/env python
"""Check recorded maps against the hidden answers (docs/atlas.md).

    uv run python scripts/check_people.py --versions v5 v5.3

About a cent a person, counted towards the day's test budget. Results are saved beside the
recordings and shown at ``/compare/``.
"""

from __future__ import annotations

import argparse
import asyncio

from career_coach.atlas.answers import AnswerInput, AnswerJudge, Checked, checks, opened, readings
from career_coach.atlas.compare import ranked
from career_coach.atlas.people import FOLDER, people, recording, versions
from career_coach.db import close_pool
from career_coach.evals.runner import require_local_db
from career_coach.evals.spend import cap_spending
from career_coach.llm.factory import LLMFactory

_TOP = 20  # what a version puts forward; a bigger map should not pass by being big


async def _check(person_id: str, version: str, judge: AnswerJudge) -> None:
    person, chat = people()[person_id], recording(person_id, version)
    offered = ranked(chat)[:_TOP]
    said = await judge.run(AnswerInput(person=person, readings=readings(chat), suggestions=offered))
    done = Checked(
        person=person_id,
        judgement=said,
        opened=len(opened(person.answer, said, offered)),
        directions=len(person.answer.should_open),
    )
    file = FOLDER / version / "checks" / f"{person_id}.json"
    file.parent.mkdir(exist_ok=True)
    file.write_text(done.model_dump_json(indent=1) + "\n")


async def _main(wanted: list[str]) -> None:
    require_local_db()
    book = cap_spending()
    before, judge = book.spent(), AnswerJudge(LLMFactory())
    try:
        await asyncio.gather(
            *(_check(p, v, judge) for p in people() for v in versions(p) if v in wanted)
        )
    finally:
        await close_pool()
        print(f"spent ${book.spent() - before:.3f}, ${book.spent():.2f} today")
    for one in checks():
        print(one)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--versions", nargs="+", required=True)
    asyncio.run(_main(parser.parse_args().versions))
