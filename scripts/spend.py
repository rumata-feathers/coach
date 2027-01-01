"""Show what testing spent per day, and warn when the search allowance runs low.

Usage: ``uv run python scripts/spend.py``
"""

from __future__ import annotations

import httpx

from career_coach.config import get_settings
from career_coach.evals.spend import DAILY_CAP_USD, ledger

_LOW = 0.9


def main() -> None:
    """Print the daily totals and the Tavily usage."""
    book = ledger()
    for day in book.days()[-7:]:
        print(f"{day}  ${book.spent(day):.2f} of ${DAILY_CAP_USD:.2f}")
    key = get_settings().tavily_api_key
    if not key:
        return
    reply = httpx.get("https://api.tavily.com/usage", headers={"Authorization": f"Bearer {key}"})
    reply.raise_for_status()
    account = reply.json()["account"]
    for name in ("plan", "paygo"):
        used, limit = account.get(f"{name}_usage") or 0, account.get(f"{name}_limit")
        low = "  LOW" if limit and used >= _LOW * limit else ""
        print(f"Tavily {name}: {used} of {limit} credits{low}")


if __name__ == "__main__":
    main()
