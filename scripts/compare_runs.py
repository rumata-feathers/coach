#!/usr/bin/env python
"""Compare two simulation runs blind, student by student.

    uv run python scripts/compare_runs.py reports/simulation/a.json reports/simulation/b.json

Each pair is judged twice with the order swapped, so a judge that favours
whatever it reads first cancels out. Prints wins for A, wins for B and ties.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections import Counter
from pathlib import Path

from career_coach.db import close_pool
from career_coach.evals.agents import PairJudge
from career_coach.evals.models import PairInput, PairVerdict, PersonaRun, load_personas
from career_coach.evals.runner import require_local_db
from career_coach.evals.spend import cap_spending
from career_coach.llm.factory import LLMFactory

_ROOT = Path(__file__).resolve().parents[1]
_QUESTIONS = [name for name in PairVerdict.model_fields if name != "why"]


def _load(path: Path) -> dict[str, PersonaRun]:
    runs = [PersonaRun.model_validate(r) for r in json.loads(path.read_text())["runs"]]
    return {r.persona_id: r for r in runs}


async def _main(args: argparse.Namespace) -> None:
    require_local_db()
    personas = {p.id: p for p in load_personas(_ROOT / "evals" / "personas.yaml")}
    a, b = _load(args.a), _load(args.b)
    shared = [p for p in personas if p in a and p in b]
    judge = PairJudge(LLMFactory())

    async def one(pid: str, swap: bool) -> tuple[str, bool, PairVerdict]:
        first, second = (b[pid], a[pid]) if swap else (a[pid], b[pid])
        verdict = await judge.run(
            PairInput(persona=personas[pid], first=first.exchanges, second=second.exchanges)
        )
        return pid, swap, verdict

    try:
        results = await asyncio.gather(*(one(p, s) for p in shared for s in (False, True)))
    finally:
        await close_pool()
    score = {q: Counter[str]() for q in _QUESTIONS}
    for pid, swap, verdict in results:
        names = {"first": "B" if swap else "A", "second": "A" if swap else "B", "tie": "tie"}
        for q in _QUESTIONS:
            score[q][names[getattr(verdict, q)]] += 1
        print(f"{pid}: {names[verdict.overall]}. {verdict.why}")
    print(f"\nA = {args.a.stem}, B = {args.b.stem}, {len(results)} judgements")
    for q in _QUESTIONS:
        print(f"{q:22} A {score[q]['A']:2}  B {score[q]['B']:2}  tie {score[q]['tie']:2}")


if __name__ == "__main__":
    cap_spending()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path)
    parser.add_argument("b", type=Path)
    asyncio.run(_main(parser.parse_args()))
