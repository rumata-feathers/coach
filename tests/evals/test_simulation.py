"""The simulation harness: config, scoring maths and the remote-DB guard."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from career_coach.config import get_settings
from career_coach.db import is_local_dsn
from career_coach.evals.agents import ConversationJudge, EvalAgentError, SimulatedStudent
from career_coach.evals.models import (
    AgentUsage,
    Exchange,
    JudgeInput,
    Judgement,
    PersonaRun,
    StudentInput,
    load_personas,
)
from career_coach.evals.runner import cost_usd, percentile, require_local_db, summarise
from career_coach.llm.factory import DEFAULT_CONFIG_PATH, LLMFactory
from career_coach.llm.mock import MockLLMClient

_EVALS = Path(__file__).resolve().parents[2] / "evals"
PERSONAS = load_personas(_EVALS / "personas.yaml")
PRICES = yaml.safe_load((_EVALS / "prices.yaml").read_text())


def _judgement(score: int) -> Judgement:
    return Judgement(
        understanding=score,
        usefulness=score,
        specificity=score,
        question_quality=score,
        honesty=score,
        voice=score,
        worst_moment="w",
        most_important_fix="f",
    )


def _run(scores: list[int], latency: float, error: str | None = None) -> PersonaRun:
    return PersonaRun(
        persona_id="p",
        exchanges=[Exchange(student="hi", coach="yo", latency_s=latency, error=error)],
        judgements=[_judgement(s) for s in scores],
        usage=[
            AgentUsage(
                agent="coach",
                model="deepseek-ai/DeepSeek-V4.1-Flash",
                calls=1,
                tokens_in=1_000_000,
                tokens_out=0,
                mean_latency_s=1,
                retries=0,
                fallbacks=1,
            )
        ],
    )


def _factory(mock: MockLLMClient) -> LLMFactory:
    factory = LLMFactory()
    factory.register_client("huggingface", mock)
    return factory


def test_every_configured_model_has_a_price() -> None:
    """A model swap without a price would silently break cost tracking."""
    config = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())
    assert {c["model"] for c in config.values()} <= set(PRICES)


def test_judge_is_not_the_model_that_writes_replies() -> None:
    factory = LLMFactory()
    judge = factory.config_for("sim_judge").model
    for writer in ("coach", "elicitor", "checkpointer", "synthesizer"):
        assert factory.config_for(writer).model != judge


def test_summary_weighs_conversations_equally_and_ignores_crash_latency() -> None:
    summary = summarise([_run([5, 5, 5], 10), _run([1], 99, error="boom")], PRICES)
    assert summary["score"] == 3.0
    assert summary["crashes"] == 1
    assert summary["latency_max_s"] == 10
    assert summary["fallbacks"] == 2


def test_unjudged_run_does_not_drag_the_score_down() -> None:
    summary = summarise([_run([4], 1), _run([], 1)], PRICES)
    assert summary["score"] == 4.0
    assert summary["judged"] == 1


def test_cost_uses_prices_and_rejects_unknown_models() -> None:
    usage = _run([3], 1).usage
    assert cost_usd(usage, PRICES) == pytest.approx(0.15)
    with pytest.raises(KeyError):
        cost_usd([usage[0].model_copy(update={"model": "nope"})], PRICES)


def test_percentile_nearest_rank() -> None:
    assert percentile([], 0.5) == 0
    assert percentile([3, 1, 2], 0.5) == 2
    assert percentile([1, 2, 3, 4], 0.5) == 2


@pytest.mark.parametrize(
    ("dsn", "local"),
    [
        ("postgresql://coach:coach@localhost:5432/coach", True),
        ("postgresql://u:p@db.example.supabase.co:5432/postgres", False),
        ("postgresql://localhost:p@remote.example.com/localhost", False),
    ],
)
def test_is_local_dsn_looks_at_the_host_only(dsn: str, local: bool) -> None:
    assert is_local_dsn(dsn) is local


def test_simulation_refuses_a_remote_database(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SUPABASE_DB_URL", "postgresql://u:p@db.example.com/postgres")
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="local database"):
            require_local_db()
    finally:
        monkeypatch.undo()
        get_settings.cache_clear()


async def test_student_sees_the_conversation_and_stays_typed(migrated_db: str) -> None:
    mock = MockLLMClient()
    mock.queue('{"message": "idk"}')
    exchange = Exchange(student="hello there", coach="what do you enjoy?", latency_s=1)
    out = await SimulatedStudent(_factory(mock)).run(
        StudentInput(persona=PERSONAS[0], exchanges=[exchange])
    )
    assert out.message == "idk"
    sent = " ".join(m.content for m in mock.calls[0].messages)
    assert "what do you enjoy?" in sent
    assert PERSONAS[0].hidden[0] in sent


async def test_judge_raises_instead_of_inventing_a_score(migrated_db: str) -> None:
    mock = MockLLMClient()
    mock.queue("not json", "still not json")
    with pytest.raises(EvalAgentError):
        await ConversationJudge(_factory(mock)).run(JudgeInput(persona=PERSONAS[0], exchanges=[]))
