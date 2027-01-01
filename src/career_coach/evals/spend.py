"""A daily cap on what testing may spend, model calls and searches together.

:func:`cap_spending` meters the real provider clients themselves, so every agent a test
script touches is counted, whichever way it built its client. The live app never calls
it. Amounts are estimates from ``evals/prices.yaml``: providers do not report prices.
"""

from __future__ import annotations

import os
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from functools import wraps
from pathlib import Path
from typing import Any
from uuid import uuid4

import yaml

from career_coach.llm.anthropic import AnthropicClient
from career_coach.llm.huggingface import HuggingFaceClient
from career_coach.web.tavily import TavilyClient

DAILY_CAP_USD = 1.0
SEARCH_USD = 0.008

_ROOT = Path(__file__).resolve().parents[3]
# Shared by every container of the project, so a fresh one keeps the day's total.
_SHARED = Path("/mnt/project-files/simulation")

Call = Callable[..., Awaitable[Any]]


class Ledger:
    """What was spent per UTC day. Each process writes its own file, so none is lost."""

    def __init__(self, folder: Path, *, cap: float = DAILY_CAP_USD) -> None:
        """Keep the files under ``folder``, one directory per day."""
        self._folder = folder
        self._cap = cap
        self._name = f"{uuid4().hex}.txt"
        self._mine: dict[str, float] = {}

    def spent(self, day: str | None = None) -> float:
        """Total for ``day`` (``YYYY-MM-DD``), today by default."""
        return sum(float(f.read_text() or 0) for f in (self._folder / (day or _today())).glob("*"))

    def days(self) -> list[str]:
        """Days with any spend, oldest first."""
        return sorted(d.name for d in self._folder.glob("*") if d.is_dir())

    def add(self, usd: float) -> None:
        """Count ``usd`` towards today."""
        day = _today()
        self._mine[day] = self._mine.get(day, 0.0) + usd
        file = self._folder / day / self._name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(f"{self._mine[day]:.6f}")

    def check(self) -> None:
        """Stop the program once the cap is reached.

        ``SystemExit`` on purpose: the agents turn ordinary errors into a fallback reply,
        which would let the run carry on and score nonsense.
        """
        spent = self.spent()
        if spent >= self._cap:
            raise SystemExit(f"Testing has spent ${spent:.2f} today; the cap is ${self._cap:.2f}.")


def ledger(*, cap: float = DAILY_CAP_USD) -> Ledger:
    """The project's shared ledger, or a local one where there is no shared folder."""
    default = _SHARED if _SHARED.is_dir() else _ROOT / "reports" / "simulation"
    return Ledger(Path(os.getenv("COACH_SPEND_DIR") or default / "spend"), cap=cap)


def cap_spending(book: Ledger | None = None) -> Ledger:
    """Meter every real model call and search in this process, and stop at the cap."""
    book = book or ledger()
    book.check()
    prices = yaml.safe_load((_ROOT / "evals" / "prices.yaml").read_text())

    def model_price(response: Any) -> float:
        # An unlisted model counts as the dearest one, so it cannot slip past the cap.
        price = prices.get(response.model) or max(prices.values(), key=lambda p: p["output"])
        tokens_in, tokens_out = response.tokens_in or 0, response.tokens_out or 0
        return float(tokens_in * price["input"] + tokens_out * price["output"]) / 1_000_000

    for client in (HuggingFaceClient, AnthropicClient):
        _meter(client, "complete", book, model_price)
    for name in ("search", "fetch"):
        _meter(TavilyClient, name, book, lambda _: SEARCH_USD)
    return book


def _meter(client: type, name: str, book: Ledger, price: Callable[[Any], float]) -> None:
    original: Call = getattr(client, name)
    original = getattr(original, "__wrapped__", original)

    @wraps(original)
    async def metered(*args: Any, **kwargs: Any) -> Any:
        book.check()
        result = await original(*args, **kwargs)
        book.add(price(result))
        return result

    setattr(client, name, metered)


def _today() -> str:
    return datetime.now(UTC).date().isoformat()
