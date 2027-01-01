"""How far to trust a web page, judged by who runs the site."""

from __future__ import annotations

from typing import Literal
from urllib.parse import urlparse

SourceKind = Literal["official", "ads or self-reported pay", "other"]

_OFFICIAL_PARTS = {"gov", "gob", "gouv", "ac", "edu", "mil", "int"}
_OFFICIAL_SITES = (
    "nhs.uk",
    "ucas.com",
    "prospects.ac.uk",
    "ons.gov.uk",
    "cbs.gov.il",
    "europa.eu",
    "oecd.org",
    "icaew.com",
    "accaglobal.com",
)
_SELF_REPORTED = (
    "glassdoor",
    "indeed",
    "payscale",
    "salaryexpert",
    "ziprecruiter",
    "talent.com",
    "jooble",
    "levels.fyi",
    "reddit",
    "quora",
    "totaljobs",
    "reed.co",
    "adzuna",
    "itjobswatch",
    "linkedin",
    "paylab",
    "erieri",
    "worldsalaries",
    "salaryexplorer",
    "cwjobs",
)
_RANK: dict[SourceKind, int] = {"official": 0, "other": 1, "ads or self-reported pay": 2}


def source_kind(url: str) -> SourceKind:
    """Official bodies and universities, pay-and-ads sites, or anything else."""
    host = (urlparse(url).hostname or "").lower()
    if any(name in host for name in _SELF_REPORTED):
        return "ads or self-reported pay"
    official = host.endswith(_OFFICIAL_SITES) or _OFFICIAL_PARTS & set(host.split(".")[1:])
    return "official" if official else "other"


def trust_rank(url: str) -> int:
    """Sort key: lower is more trustworthy."""
    return _RANK[source_kind(url)]
