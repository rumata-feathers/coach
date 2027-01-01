"""Testing stops at its daily cap."""

from __future__ import annotations

from pathlib import Path

import pytest

from career_coach.evals.spend import Ledger, _meter


async def test_calls_are_counted_and_stop_at_the_cap(tmp_path: Path) -> None:
    class Client:
        calls = 0

        async def complete(self) -> str:
            self.calls += 1
            return "hi"

    book = Ledger(tmp_path, cap=0.5)
    _meter(Client, "complete", book, lambda _: 0.3)
    _meter(Client, "complete", book, lambda _: 0.3)  # twice must not count twice
    client = Client()
    await client.complete()
    assert book.spent() == pytest.approx(0.3)
    await client.complete()
    with pytest.raises(SystemExit, match="cap"):
        await client.complete()
    assert client.calls == 2


def test_processes_share_the_day_and_days_are_separate(tmp_path: Path) -> None:
    one, two = Ledger(tmp_path), Ledger(tmp_path)
    one.add(0.2)
    two.add(0.3)
    assert one.spent() == pytest.approx(0.5)
    assert one.spent("2020-01-01") == 0
    assert len(one.days()) == 1


async def test_a_failed_call_costs_nothing(tmp_path: Path) -> None:
    class Client:
        async def complete(self) -> str:
            raise RuntimeError("402")

    book = Ledger(tmp_path)
    _meter(Client, "complete", book, lambda _: 1.0)
    with pytest.raises(RuntimeError):
        await Client().complete()
    assert book.spent() == 0
