"""Live battery for the shared graph's gate: privacy, same ideas in other words, true links."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml

import career_coach.agents.base as base
from career_coach.graph.checker import GraphChecker
from career_coach.graph.models import GraphCheckInput, name_key
from career_coach.graph.service import _alike
from career_coach.llm.factory import LLMFactory

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(not os.getenv("HUGGINGFACE_API_TOKEN"), reason="needs a model"),
]
_CASES: dict[str, list[dict[str, Any]]] = yaml.safe_load(
    (Path(__file__).parent / "graph_checker.yaml").read_text()
)


async def test_the_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    async def no_log(**_: Any) -> None:
        return None

    monkeypatch.setattr(base, "log_agent_call", no_log)
    out = await GraphChecker(LLMFactory()).run(GraphCheckInput.model_validate(_CASES))
    rulings = {r.n: r for r in out.ideas}
    wrong: list[str] = []
    for n, case in enumerate(_CASES["ideas"], 1):
        ruling = rulings.get(n)
        verdict = ruling.verdict if ruling else "drop"
        kinds = {x["name"]: x["kind"] for x in case["near"]}
        if (
            ruling
            and verdict == "same"
            and not _alike(case["kind"], kinds.get(ruling.same_as, case["kind"]))
        ):
            verdict = "new"  # as in _passed
        if case["verdict"] not in ("any", verdict) and verdict not in case["verdict"].split("_or_"):
            wrong.append(f"{case['name']}: {verdict}, expected {case['verdict']}")
        if ruling and verdict == "same" and ruling.same_as != case.get("same_as", ruling.same_as):
            wrong.append(f"{case['name']}: same as {ruling.same_as}")
        # What code lets through: see _passed in the service.
        stuck = ruling and ruling.personal and name_key(ruling.name) == name_key(case["name"])
        stored = ruling and verdict != "drop" and not stuck
        shown = f"{ruling.name} {ruling.about}".lower() if ruling and stored else ""
        if case.get("hides") and case["hides"] in shown:
            wrong.append(f"{case['name']}: still says {case['hides']!r}")
    kept = {r.n for r in out.links if r.true}
    for n, link in enumerate(_CASES["links"], 1):
        if n in kept and not link["holds"]:
            wrong.append(f"{link['source']} {link['relation']} {link['target']}: false, let in")
    # A missing link costs little, so the gate may be too careful once.
    found = sum(link["holds"] for n, link in enumerate(_CASES["links"], 1) if n in kept)
    if found < sum(link["holds"] for link in _CASES["links"]) - 1:
        wrong.append(f"only {found} true links kept")
    assert not wrong, "\n".join(wrong)
