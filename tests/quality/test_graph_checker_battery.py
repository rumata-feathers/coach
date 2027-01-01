"""Live battery for the shared graph's gate: privacy, same ideas in other words, true links."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest
import yaml

import career_coach.agents.base as base
from career_coach.graph.checker import GraphChecker
from career_coach.graph.models import GraphCheckInput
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
        if case["verdict"] not in ("any", verdict) and verdict not in case["verdict"].split("_or_"):
            wrong.append(f"{case['name']}: {verdict}, expected {case['verdict']}")
        if ruling and verdict == "same" and ruling.same_as != case.get("same_as", ruling.same_as):
            wrong.append(f"{case['name']}: same as {ruling.same_as}")
        kept = f"{ruling.name} {ruling.about}".lower() if ruling and verdict != "drop" else ""
        if case.get("hides") and case["hides"] in kept:
            wrong.append(f"{case['name']}: still says {case['hides']!r}")
    for n, link in enumerate(_CASES["links"], 1):
        if (n in out.links) != link["holds"]:
            wrong.append(f"{link['source']} {link['relation']} {link['target']}: {n in out.links}")
    assert not wrong, "\n".join(wrong)
