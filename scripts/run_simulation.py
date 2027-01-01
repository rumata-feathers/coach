#!/usr/bin/env python
"""Hold simulated student conversations with the coach and score them.

    uv run python scripts/run_simulation.py --label my-change
    uv run python scripts/run_simulation.py --persona no_idea --turns 2

Personas run in parallel, turns within one are sequential. Needs
HUGGINGFACE_API_TOKEN (and TAVILY_API_KEY for research turns) and a local,
migrated Postgres; it refuses a remote one. Writes <out>/<label>.md and .json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
from pathlib import Path

import yaml

from career_coach.db import close_pool
from career_coach.evals.models import PersonaRun, load_personas
from career_coach.evals.runner import (
    cost_usd,
    render_markdown,
    require_local_db,
    run_persona,
    summarise,
)
from career_coach.evals.spend import cap_spending
from career_coach.llm.factory import LLMFactory
from career_coach.web.factory import get_client, use_client
from career_coach.web.saved import SavedSearchClient

_ROOT = Path(__file__).resolve().parents[1]


async def _main(args: argparse.Namespace) -> None:
    require_local_db()
    personas = load_personas(_ROOT / "evals" / "personas.yaml")
    if args.persona:
        known = {p.id for p in personas}
        unknown = set(args.persona) - known
        if unknown:
            raise SystemExit(f"Unknown persona(s) {sorted(unknown)}; choose from {sorted(known)}")
        personas = [p for p in personas if p.id in args.persona]
    prices = yaml.safe_load((_ROOT / "evals" / "prices.yaml").read_text())
    live = get_client("researcher") if args.live_search else None
    use_client(SavedSearchClient(args.out / "saved_searches.jsonl", live=live))
    factory = LLMFactory()
    try:
        results = await asyncio.gather(
            *(
                run_persona(p, factory, turns=args.turns, judges=args.judges, partner=args.partner)
                for p in personas
                for _ in range(args.repeat)
            ),
            return_exceptions=True,
        )
    finally:
        await close_pool()
    runs = [r for r in results if isinstance(r, PersonaRun)]
    failures = [r for r in results if isinstance(r, BaseException)]
    for f in failures:
        logging.error("Conversation lost: %r", f)
    if not runs:
        raise SystemExit("No conversation completed.")
    summary = summarise(runs, prices)
    summary["lost_conversations"] = len(failures)
    summary["run_cost_usd"] = round(sum(cost_usd(r.usage, prices) for r in runs), 4)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.label}.md").write_text(render_markdown(runs, summary, args.label))
    payload = {"summary": summary, "runs": [r.model_dump() for r in runs]}
    (args.out / f"{args.label}.json").write_text(json.dumps(payload, indent=1))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    cap_spending()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", default="latest")
    parser.add_argument("--persona", action="append", help="persona id; repeatable")
    parser.add_argument(
        "--partner",
        choices=["coach", "mentor", "plain"],
        default="coach",
        help="who the students talk to; plain = the same kind of model with no product around it",
    )
    parser.add_argument("--turns", type=int, default=4)
    parser.add_argument("--judges", type=int, default=2)
    parser.add_argument(
        "--live-search",
        action="store_true",
        help="spend real searches, and save what they find for later runs",
    )
    parser.add_argument("--repeat", type=int, default=1, help="conversations per persona")
    parser.add_argument("--out", type=Path, default=_ROOT / "reports" / "simulation")
    logging.basicConfig(level=logging.WARNING)
    asyncio.run(_main(parser.parse_args()))
