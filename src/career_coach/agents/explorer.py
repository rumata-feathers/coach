"""Explorer: shows one branch of the career tree at a time.

Overviews (``market``, ``field``, ``branch``) are one short model call checked
by code. ``role`` and ``apply`` also receive the Researcher's findings, cite
them, and go through the Critic. Length limits are enforced here, after the
model, so a wordy draft can never reach the student.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from typing import Any
from uuid import UUID

from career_coach.agents.base import Agent
from career_coach.llm.factory import LLMFactory
from career_coach.models.agent_io import Citation, ResearchBrief
from career_coach.models.cognition import OpenQuestion, UserView
from career_coach.models.explorer import (
    LEVEL_RULES,
    ExplorerDraft,
    ExplorerInput,
    ExplorerOutput,
    OptionKind,
)
from career_coach.production.prechecks import PrecheckName, PrecheckResult, run_prechecks

logger = logging.getLogger("career_coach.agents.explorer")

_MAX_RECENT_TURNS = 4
_MARKER = re.compile(r"\s*\[(\d+)\]")
# Facts that go stale or are easy to invent: money and calendar dates.
_HARD_FACT = re.compile(
    r"[£$€]\s?\d|\b\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|"
    r"September|October|November|December)\b",
    re.IGNORECASE,
)
_WIDE_KINDS: dict[OptionKind, tuple[PrecheckName, str]] = {
    "own": ("missing_own", "working for yourself"),
    "rare": ("missing_rare", "a job few people hear about"),
}
_FACTS_EXTRA_WORDS = 50  # an overview that also answers "what does it pay?"
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


class Explorer(Agent):
    """Writes one level of the career tree."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``explorer`` model config."""
        super().__init__("explorer", factory)

    async def run(self, data: ExplorerInput, *, user_id: UUID | None = None) -> ExplorerOutput:
        """Draft, check, retry once on a failed check, then enforce the limits."""
        sources = _number_sources(data.research)
        draft, out = await self._attempt(data, sources, data.critic_feedback, user_id)
        check = self.check(data, draft, has_sources=bool(sources))
        if not check.passed and out.fallback_reason is None:
            logger.info("explorer pre-check failed (%s); retrying once.", check.failures)
            spent = (out.tokens_in, out.tokens_out)
            draft, out = await self._attempt(data, sources, check.feedback, user_id)
            check = self.check(data, draft, has_sources=bool(sources))
            out.retry_count = 1
            out.tokens_in += spent[0]
            out.tokens_out += spent[1]
        fitted = fit_to_level(draft, data)
        text, citations = _cite(render(fitted, data), sources)
        out.response_text = text
        out.citations = citations
        out.options = [
            o.model_copy(update={"line": _MARKER.sub("", o.line)}) for o in fitted.options
        ]
        out.precheck_failures = list(check.failures)
        return out

    async def _attempt(
        self,
        data: ExplorerInput,
        sources: list[Citation],
        feedback: str | None,
        user_id: UUID | None,
    ) -> tuple[ExplorerDraft, ExplorerOutput]:
        place = data.path[-1] if data.path else None

        def fallback() -> ExplorerDraft:
            lead = self.render_prompt("explorer_fallback.j2", place=place).strip()
            return ExplorerDraft(lead=lead)

        result = await self.run_structured(
            system_template="explorer_system.j2",
            user_template="explorer_user.j2",
            context={
                "level": data.level,
                "rule": LEVEL_RULES[data.level],
                "max_words": _max_words(data),
                "researched": data.research is not None,
                "path": data.path,
                "specific_ask": data.specific_ask,
                "user_message": data.user_message,
                "facts": data.user_facts,
                "interests": data.interests,
                "recent_turns": data.recent_turns[-_MAX_RECENT_TURNS:],
                "findings": _findings_for_prompt(data.research, sources),
                "current_date": date.today().isoformat(),
                "feedback": feedback,
            },
            output_model=ExplorerDraft,
            fallback=fallback,
            user_id=user_id,
            log_input={"level": data.level, "path": data.path, "sources": len(sources)},
        )
        return result.value, ExplorerOutput(
            response_text="",
            fallback_reason=result.fallback_reason,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
        )

    @staticmethod
    def check(data: ExplorerInput, draft: ExplorerDraft, *, has_sources: bool) -> PrecheckResult:
        """Shape, length and sourcing checks for this level."""
        rule = LEVEL_RULES[data.level]
        text = render(draft, data)
        result = run_prechecks(text, max_questions=1)
        words = len(text.split())
        if words > _max_words(data):
            result.failures.append("too_long")
            result.details.append(
                f"too_long: {words} words; the limit is {_max_words(data)}. Cut detail, "
                "not options. The student can ask for more."
            )
        if len(draft.options) < rule.min_options:
            result.failures.append("too_few_options")
            result.details.append(
                f"too_few_options: {len(draft.options)} given; give {rule.min_options} "
                f"to {rule.max_options}."
            )
        kinds = {o.kind for o in draft.options}
        for kind, (failure, name) in _WIDE_KINDS.items() if rule.wide else ():
            if kind not in kinds:
                result.failures.append(failure)
                result.details.append(
                    f'{failure}: no option has kind "{kind}" ({name}). Add a concrete '
                    "one that fits this place and this student, unless they ruled it out."
                )
        if draft.question and was_asked(draft.question, data):
            result.failures.append("repeated_question")
            result.details.append(
                f'repeated_question: "{draft.question}" was already asked. Ask something new, '
                "or leave the question empty."
            )
        if data.research is not None:
            claims = [(p.label, p.text) for p in draft.points]
            claims += [(o.name, o.line) for o in draft.options] + [("lead", draft.lead)]
            loose = [
                name
                for name, text in claims
                if _HARD_FACT.search(text) and not _MARKER.search(text)
            ]
            if loose:
                fix = "Cite the finding it came from" if has_sources else "Leave the figure out"
                result.failures.append("uncited_fact")
                result.details.append(
                    f"uncited_fact: {', '.join(loose)} states money or a date without a source. "
                    f"{fix}."
                )
        return result


# ------------------------------------------------------------------ pure helpers


def render(draft: ExplorerDraft, data: ExplorerInput) -> str:
    """Turn a draft into the reply text.

    In overviews the options are the content, so they are written out. Lower
    down they are only next steps, which the screen shows as buttons.
    """
    blocks = [draft.lead.strip()]
    if draft.points:
        blocks.append("\n".join(f"- **{p.label}:** {p.text.strip()}" for p in draft.points))
    if draft.options and not LEVEL_RULES[data.level].researched:
        blocks.append("\n".join(f"- **{o.name}:** {o.line.strip()}" for o in draft.options))
    if draft.question.strip():
        blocks.append(draft.question.strip())
    return "\n\n".join(blocks)


def fit_to_level(draft: ExplorerDraft, data: ExplorerInput) -> ExplorerDraft:
    """Force a draft inside its level's limits without cutting a sentence in half."""
    rule = LEVEL_RULES[data.level]
    kept = [o for o in draft.options if o.kind != "usual"][: rule.max_options]
    spare = rule.max_options - len(kept)
    kept += [o for o in draft.options if o.kind == "usual"][:spare]
    kept.sort(key=draft.options.index)
    fitted = draft.model_copy(
        update={
            "options": kept,
            "points": list(draft.points[: rule.max_points]),
        }
    )

    if was_asked(fitted.question, data):
        fitted.question = ""

    def too_long() -> bool:
        return len(render(fitted, data).split()) > _max_words(data)

    if too_long():
        fitted.options = [
            o.model_copy(update={"line": _first_sentence(o.line)}) for o in fitted.options
        ]
    while too_long() and len(_SENTENCE_END.split(fitted.lead.strip())) > 1:
        fitted.lead = " ".join(_SENTENCE_END.split(fitted.lead.strip())[:-1])
    while too_long() and len(fitted.points) > 1:
        fitted.points.pop()
    while too_long() and not rule.researched and len(fitted.options) > rule.min_options:
        # Keep the two kinds students rarely hear about; drop the last usual one.
        usual = [i for i, o in enumerate(fitted.options) if o.kind == "usual"]
        fitted.options.pop(usual[-1] if usual else -1)
    return fitted


def _max_words(data: ExplorerInput) -> int:
    rule = LEVEL_RULES[data.level]
    extra = _FACTS_EXTRA_WORDS if data.research is not None and not rule.researched else 0
    return rule.max_words + extra


def was_asked(question: str, data: ExplorerInput) -> bool:
    """True when a recent reply already ended with (nearly) this question."""
    view = UserView(open_questions_queue=[OpenQuestion(question=question or "-")])
    replies = [t.assistant_message or "" for t in data.recent_turns]
    return not view.without_asked(replies).open_questions_queue


def _first_sentence(text: str) -> str:
    return _SENTENCE_END.split(text.strip())[0]


def _key(c: Citation) -> str:
    return c.url or c.kb_path or ""


def _number_sources(brief: ResearchBrief | None) -> list[Citation]:
    """Every distinct source in the brief, in first-use order."""
    seen: dict[str, Citation] = {}
    for finding in brief.findings if brief else []:
        for c in finding.citations:
            seen.setdefault(_key(c), c)
    return list(seen.values())


def _findings_for_prompt(
    brief: ResearchBrief | None, sources: list[Citation]
) -> list[dict[str, Any]]:
    index = {_key(c): i for i, c in enumerate(sources, start=1)}
    return [
        {
            "claim": f.claim,
            "confidence": f.confidence,
            "sources": sorted({index[_key(c)] for c in f.citations}),
        }
        for f in (brief.findings if brief else [])
    ]


def _cite(text: str, sources: list[Citation]) -> tuple[str, list[Citation]]:
    """Renumber markers to the sources actually used and drop invalid ones."""
    used: list[int] = []

    def swap(match: re.Match[str]) -> str:
        n = int(match.group(1))
        if not 1 <= n <= len(sources):
            return ""
        if n not in used:
            used.append(n)
        return f" [{used.index(n) + 1}]"

    new_text = _MARKER.sub(swap, text)
    return new_text, [sources[n - 1] for n in used]
