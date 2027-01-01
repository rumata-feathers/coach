#!/usr/bin/env python
"""Compare atlas systems on the same conversations, blind (docs/atlas.md).

    uv run python scripts/atlas_trial.py --label first --cases evals/atlas_cases.yaml
    uv run python scripts/atlas_trial.py --label cut --systems team team-advocate

``team-advocate`` is the team without its advocate; any agent or lens can be left out.
Real conversations live outside the repository: pass their file with ``--cases`` and an
``--out`` folder outside it too.
"""

from __future__ import annotations

import argparse
import asyncio
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

import yaml

from career_coach.atlas.systems import SYSTEMS, System
from career_coach.atlas.trial import (
    AtlasJudge,
    Case,
    Run,
    Verdict,
    converse,
    judge_blind,
    load_cases,
)
from career_coach.db import close_pool
from career_coach.evals.runner import require_local_db
from career_coach.evals.spend import Ledger, cap_spending, ledger
from career_coach.llm.factory import LLMFactory

_ROOT = Path(__file__).resolve().parents[1]
_SCORES = ("reasons", "branches", "keeps", "holds", "talk")


def _build(spec: str, factory: LLMFactory) -> System:
    name, *without = spec.split("-")
    return SYSTEMS[name](factory, without=without)


def _cost(run: Run) -> float:
    prices = yaml.safe_load((_ROOT / "evals" / "prices.yaml").read_text())
    config = yaml.safe_load((_ROOT / "config" / "models.yaml").read_text())
    total = 0.0
    for call in (c for t in run.turns for c in t.calls):
        price = prices[config[f"atlas_{call.agent}"]["model"]]
        total += call.tokens_in * price["input"] + call.tokens_out * price["output"]
    return total / 1_000_000


def _transcript(case: Case, run: Run) -> str:
    lines = [f"# {case.id}, {run.system}"]
    seen: set[str] = set()
    for message, turn in zip(case.messages, run.turns, strict=False):
        lines += [f"\n**Person:** {message}", f"\n**Mentor** ({turn.reply_seconds:.0f}s, map "]
        lines[-1] += f"{turn.total_seconds:.0f}s): {turn.reply}\n"
        for key, b in turn.map.branches.items():
            if key not in seen:
                lines.append(f"  + {b.name} [{b.parent}] {b.fit}: {b.why}")
        seen |= turn.map.branches.keys()
        lines += [f"  ~ {note}" for note in turn.notes]
    last = run.turns[-1].map
    lines += ["\nReasons:"] + [
        f"- {r.name} ({r.standing}): {r.reading}" for r in last.reasons.values()
    ]
    return "\n".join(lines)


async def _main(args: argparse.Namespace, book: Ledger) -> None:
    require_local_db()
    factory = LLMFactory()
    cases = {c.id: c for path in args.cases for c in load_cases(path)}
    if args.only:
        cases = {k: v for k, v in cases.items() if k in args.only}
    out = args.out / args.label
    out.mkdir(parents=True, exist_ok=True)
    before = book.spent()

    async def play(spec: str, case: Case) -> Run:
        file = out / f"{case.id}.{spec}.json"
        if file.exists():
            return Run.model_validate_json(file.read_text())
        run = await converse(spec, _build(spec, factory), case)
        file.write_text(run.model_dump_json(indent=1))
        (out / f"{case.id}.{spec}.md").write_text(_transcript(case, run))
        return run

    try:
        runs = await asyncio.gather(*(play(s, c) for c in cases.values() for s in args.systems))
        for spec in args.systems:
            turns = [t for r in runs if r.system == spec for t in r.turns]
            cost = sum(_cost(r) for r in runs if r.system == spec) / len(turns)
            failed = sum(c.failed for t in turns for c in t.calls)
            print(
                f"{spec:20} ${cost:.4f} a reply, reply {mean(t.reply_seconds for t in turns):.0f}s, "
                f"map {mean(t.total_seconds for t in turns):.0f}s, {failed} failed calls"
            )
        print(f"conversations cost ${book.spent() - before:.3f}")
        if args.judgements:
            await _judge(args, factory, cases, list(runs), out)
        print(f"total ${book.spent() - before:.3f}")
    finally:
        await close_pool()


async def _judge(
    args: argparse.Namespace,
    factory: LLMFactory,
    cases: dict[str, Case],
    runs: list[Run],
    out: Path,
) -> None:
    judge = AtlasJudge(factory)

    async def one(case: Case, n: int) -> tuple[str, Verdict]:
        mine = [r for r in runs if r.case == case.id]
        verdict = await judge_blind(judge, case, mine, random.Random(f"{case.id}{n}"))
        (out / f"{case.id}.verdict{n}.json").write_text(verdict.model_dump_json(indent=1))
        return case.id, verdict

    found = await asyncio.gather(
        *(one(c, n) for c in cases.values() for n in range(args.judgements))
    )
    scores: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for case_id, verdict in found:
        print(f"{case_id}: {' > '.join(verdict.best_first)}. {verdict.why}")
        for m in verdict.systems:
            for name in _SCORES:
                scores[m.label][name].append(getattr(m, name))
            scores[m.label]["checks"].append(mean(c.passed for c in m.checks))
            if m.label in verdict.best_first:
                scores[m.label]["place"].append(verdict.best_first.index(m.label) + 1)
            print(f"   {m.label}: {m.worst}")
    for label, table in scores.items():
        print(f"{label:20} " + "  ".join(f"{k} {mean(v):.2f}" for k, v in table.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--cases", type=Path, nargs="+", default=[_ROOT / "evals/atlas_cases.yaml"])
    parser.add_argument("--only", nargs="*")
    parser.add_argument("--systems", nargs="+", default=list(SYSTEMS))
    parser.add_argument("--judgements", type=int, default=2, help="blind readings per person")
    parser.add_argument("--out", type=Path, default=_ROOT / "reports" / "atlas")
    parser.add_argument("--cap", type=float, help="today's cap, when the owner agreed to more")
    parsed = parser.parse_args()
    book = ledger() if parsed.cap is None else ledger(cap=parsed.cap)
    asyncio.run(_main(parsed, cap_spending(book)))
