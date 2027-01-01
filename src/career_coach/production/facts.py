"""Keep unsupported facts away from the student.

Prompts ask for sources; this module makes sure. A sentence that states pay, a
percentage or a date must carry a source number, and every figure in it must
really be on a page it cites. What the person told us themselves needs no source.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date

_MONTHS = (
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|June?|July?|Aug(?:ust)?|"
    r"Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
)
_HARD_FACT = re.compile(
    r"[£$€₪₦₹]\s?\d"
    r"|\d\s?(?:%|percent|per cent)"
    r"|\b\d[\d,.]*k\b"
    r"|\b\d[\d,]*\s?(?:pounds|dollars|euros|shekels|naira|NIS|ILS|NGN|GBP|USD|EUR)\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?{_MONTHS}\b"
    rf"|\b{_MONTHS}\s+\d"
    r"|\bapplications?\s+(?:are\s+|is\s+)?(?:now\s+)?(?:open|close)",
    re.IGNORECASE,
)
_MARKER = re.compile(r"\[(\d+)\]")
_RANGE_K = re.compile(r"(\d[\d.,]*)\s?(?:-|\u2013|to)\s?([£$€₪₦₹]?\d[\d.,]*)\s?k\b", re.IGNORECASE)
_NUMBER = re.compile(r"\d[\d,]*(?:\.\d+)?(?:\s?[km]\b)?", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?!\[)|(?<=[.!?]\s\[\d\])\s+")
_LABEL = re.compile(r"\b(?:year|level|grade|age|aged)s?\s+\d+", re.IGNORECASE)  # names, not figures
_SMALL = 10  # "two or 3 years" is talk, not a statistic
_TOLERANCE = 0.03  # a rounded figure still counts as the source's figure


def numbers_in(text: str) -> set[float]:
    """Every number in ``text``, with 30k, 30,000 and 1.2m on one scale."""
    spelled = _RANGE_K.sub(r"\1k to \2k", text)
    found: set[float] = set()
    for raw in _NUMBER.findall(spelled):
        token = raw.lower().replace(",", "").replace(" ", "")
        scale = {"k": 1_000, "m": 1_000_000}.get(token[-1], 1)
        try:
            found.add(float(token.rstrip("km").rstrip(".")) * scale)
        except ValueError:
            continue
    return found


def _covered(figure: float, known: set[float]) -> bool:
    return any(abs(figure - k) <= _TOLERANCE * max(figure, k) for k in known)


def unsupported(reply: str, findings: Sequence[str], said: str) -> list[str]:
    """Sentences of ``reply`` with a hard fact that no cited finding backs.

    Args:
        reply: The draft, with ``[n]`` markers pointing into ``findings``.
        findings: Text of each finding, in marker order.
        said: Everything the person has told us.
    """
    theirs = numbers_in(said)
    now = f"{date.today():%B %Y}"  # "it is January 2027" needs no source
    bad: list[str] = []
    for line in reply.splitlines():
        for sentence in _SENTENCE.split(line):
            cited = [int(n) for n in _MARKER.findall(sentence)]
            bare = _LABEL.sub("", _MARKER.sub("", sentence)).replace(now, "")
            figures = {n for n in numbers_in(bare) if n >= _SMALL and not _covered(n, theirs)}
            if not cited:
                # Without figures of its own, "applications are open" is still a claim.
                claim = _HARD_FACT.search(bare)
                if claim and (figures or not re.search(r"\d", claim.group())):
                    bad.append(sentence)
                continue
            if any(not 1 <= n <= len(findings) for n in cited):
                bad.append(sentence)
                continue
            source = set().union(*(numbers_in(findings[n - 1]) for n in cited))
            if any(not _covered(f, source) for f in figures):
                bad.append(sentence)
    return bad


def without(reply: str, sentences: Sequence[str], *, instead: str = "") -> str:
    """``reply`` with ``sentences`` taken out and ``instead`` where the first one was."""
    kept: list[str] = []
    for line in reply.splitlines():
        parts: list[str] = []
        for part in _SENTENCE.split(line):
            if part.removeprefix("- ") not in {s.removeprefix("- ") for s in sentences}:
                parts.append(part)
            elif instead:
                parts.append(instead)
                instead = ""
        joined = " ".join(parts).strip()
        if joined or not line.strip():
            kept.append(joined)
    return re.sub(r"\n{3,}", "\n\n", "\n".join(kept)).strip()
