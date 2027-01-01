"""Deterministic Critic pre-checks for v2 producers (SPEC_v2 §6).

Cheap regex checks that run before any LLM Critic. A failure gives the
producer one retry with the returned feedback.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

PrecheckName = Literal[
    "multiple_questions",
    "premature_advice",
    "committee_voice",
    "process_narration",
    "too_long",
    "too_few_options",
    "uncited_fact",
    "repeated_question",
    "missing_own",
    "missing_rare",
]

_ADVICE = re.compile(
    r"\b(?:you\s+(?:should|need\s+to|ought\s+to|must)"
    r"|I(?:\s+would|'d)?\s+(?:recommend|suggest|advise)"
    r"|my\s+advice"
    r"|the\s+best\s+(?:move|option|choice)\s+(?:is|would\s+be)"
    r"|(?:^|[.!?]\s+)(?:consider|try|look\s+into|start\s+by|make\s+sure|apply\s+to|focus\s+on)\b)",
    re.IGNORECASE | re.MULTILINE,
)

_AGENT_NAMES = (
    r"(?:coach|critic|researcher|synthesi[sz]er|navigator|elicitor|checkpointer|"
    r"supervisor|orchestrator|understander|profiler|user\s+modeler|session\s+theorist)"
)
_REPORTING_VERBS = (
    r"(?:suggests?|says|said|thinks|argues?|notes?|raises?|points?\s+out|recommends?|"
    r"found|believes?|proposes?|flags?|disagrees?|agrees?)"
)
_COMMITTEE = re.compile(
    r"(?:(?<!play\s)(?<!playing\s)\bdevil['\u2019]?s[\s-]+advocate\b"
    r"|\bthe\s+" + _AGENT_NAMES + r"\s+(?:\w+\s+){0,2}?" + _REPORTING_VERBS + r"\b"
    r"|\bthe\s+coach['\u2019]s\s+(?:\w+\s+)?(?:reframe|point|view|answer|advice|analysis|take|read|"
    r"suggestion|recommendation)\b"
    r"|\bour\s+(?:team|agents|panel)\b|\bmy\s+(?:colleagues|agents)\b)",
    re.IGNORECASE,
)


# The reply describing its own machinery: claims of internal checking the
# student cannot verify, or references to stored data about them.
_PROCESS = re.compile(
    r"(?:\bI(?:\s+(?:did|have|also|just)|['\u2019]ve)?\s+(?:stress|pressure)[\s-]?test(?:ed)?\b"
    r"|\byour\s+(?:user\s+)?profile\s+(?:flags|says|shows|suggests|indicates)\b"
    r"|\b(?:not|nothing)\s+in\s+my\s+(?:sources|findings|notes)\b"
    r"|\bno\s+(?:live\s+)?research\s+(?:came\s+back|was\s+(?:returned|available|retrieved))\b)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class PrecheckResult:
    """Which checks failed, with feedback the producer can act on."""

    failures: list[PrecheckName] = field(default_factory=list)
    details: list[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        """True when no check failed."""
        return not self.failures

    @property
    def feedback(self) -> str:
        """One line per failure, for the retry prompt."""
        return "\n".join(self.details)


def run_prechecks(
    text: str,
    *,
    max_questions: int | None = None,
    ban_advice: bool = False,
) -> PrecheckResult:
    """Run the deterministic checks that apply to this producer.

    Args:
        text: The user-facing reply.
        max_questions: Fail when the reply has more question marks than this.
        ban_advice: Fail on advice verbs (``premature_advice``).

    ``committee_voice`` and ``process_narration`` always run.
    """
    result = PrecheckResult()
    if max_questions is not None:
        count = text.count("?")
        if count > max_questions:
            result.failures.append("multiple_questions")
            result.details.append(
                f"multiple_questions: the reply asks {count} questions; ask at most "
                f"{max_questions}. Keep only the one that matters most."
            )
    if ban_advice:
        match = _ADVICE.search(text)
        if match:
            result.failures.append("premature_advice")
            result.details.append(
                f'premature_advice: "{match.group(0).strip()}" gives advice. This turn is for '
                "understanding the student, not advising them."
            )
    match = _COMMITTEE.search(text)
    if match:
        result.failures.append("committee_voice")
        result.details.append(
            f'committee_voice: "{match.group(0).strip()}" exposes internal roles. Speak as one '
            "coach in the first person."
        )
    match = _PROCESS.search(text)
    if match:
        result.failures.append("process_narration")
        result.details.append(
            f'process_narration: "{match.group(0).strip()}" describes how the answer was made. '
            "Say the conclusion and what it rests on instead."
        )
    return result
