"""The career map: many ways to earn a living, used to widen the coach's thinking."""

from __future__ import annotations

import random
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from career_coach.models.mentor import MapRoute

_PATH = Path(__file__).resolve().parents[3] / "kb" / "career_map.yaml"
_SHARE = 0.4  # of each field shown per reply


@lru_cache(maxsize=1)
def load_career_map() -> dict[str, list[MapRoute]]:
    """Every field and its routes, read once per process."""
    raw = yaml.safe_load(_PATH.read_text())
    return TypeAdapter(dict[str, list[MapRoute]]).validate_python(raw)


def sample_career_map(rng: random.Random | None = None) -> dict[str, list[MapRoute]]:
    """A random part of every field.

    Each reply sees a different part, so the same few unusual ideas are not
    offered to everyone.
    """
    pick = rng or random.Random()
    return {
        field: pick.sample(routes, max(1, int(len(routes) * _SHARE)))
        for field, routes in load_career_map().items()
    }
