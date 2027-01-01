"""Mentor: gets to know a person, says what it sees, then opens up the options.

One model call reads the portrait, the conversation and a random part of the
career map, and writes the reply and the updated portrait (docs/mentor.md).
When it needs figures it returns search queries and is called again with the
findings. Code checks each draft, above all that nothing is recommended before
we know the person, and sends a bad one back once.
"""

from __future__ import annotations

import re
from datetime import date
from typing import Literal
from uuid import UUID

from career_coach.agents.base import Agent
from career_coach.agents.explorer import cite
from career_coach.kb.career_map import sample_career_map
from career_coach.llm.factory import LLMFactory
from career_coach.models.mentor import MentorDraft, MentorInput, MentorOutput, Portrait

_MAX_WORDS: dict[Literal["talk", "open", "deep"], int] = {"talk": 90, "open": 230, "deep": 250}
_SLACK = 1.3  # models count words badly; only clear overruns are sent back
_MAX_TALK_TURNS = 5  # nobody should be questioned for longer than this
_FIGURE = re.compile(r"[£$€₪₦]\s?\d|\d\s?%")
_MAX_FIGURES = 5
_NAMED = re.compile(r"\*\*[^*]+\*\*")


class Mentor(Agent):
    """Writes one reply of the mentor conversation."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``mentor`` model config."""
        super().__init__("mentor", factory)

    def opening(self) -> str:
        """The first thing the mentor says, before the person has written."""
        return self.render_prompt("mentor_opening.j2").strip()

    async def run(self, data: MentorInput, *, user_id: UUID | None = None) -> MentorOutput:
        """Draft, check, and redraft once when a check fails."""
        draft, out = await self._attempt(data, user_id)
        problems = {} if out.fallback_reason else check(draft, data)
        if problems:
            spent = (out.tokens_in, out.tokens_out)
            notes = [data.feedback or "", *problems.values()]
            again = data.model_copy(update={"feedback": "\n".join(n for n in notes if n)})
            second, out = await self._attempt(again, user_id)
            if out.fallback_reason is None:
                draft = second
                problems = check(draft, data)
            out.tokens_in += spent[0]
            out.tokens_out += spent[1]
        sources = [f.citations[0] for f in data.findings or []]
        out.response_text, out.citations = cite(draft.reply.strip(), sources)
        out.kind = draft.kind
        out.portrait = draft.portrait if draft.portrait != Portrait() else data.portrait
        out.search = draft.search[:3] if data.findings is None else []
        out.failures = list(problems)
        return out

    async def _attempt(
        self, data: MentorInput, user_id: UUID | None
    ) -> tuple[MentorDraft, MentorOutput]:
        def fallback() -> MentorDraft:
            return MentorDraft(reply=self.render_prompt("mentor_fallback.j2").strip())

        ready = may_open(data.portrait, data)
        result = await self.run_structured(
            system_template="mentor_system.j2",
            user_template="mentor_user.j2",
            context={
                "career_map": sample_career_map(),
                "words": _MAX_WORDS,
                "current_date": date.today().isoformat(),
                "opening": self.opening(),
                "portrait": data.portrait.model_dump(),
                "knows_enough": ready,
                "recent_turns": data.recent_turns,
                "user_message": data.user_message,
                "findings": data.findings,
                "feedback": data.feedback,
            },
            output_model=MentorDraft,
            fallback=fallback,
            user_id=user_id,
            log_input={"ready": ready, "findings": len(data.findings or [])},
        )
        return result.value, MentorOutput(
            response_text="",
            kind=result.value.kind,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            fallback_reason=result.fallback_reason,
        )


# ------------------------------------------------------------------ pure helpers


def may_open(portrait: Portrait, data: MentorInput) -> bool:
    """Whether directions may be laid out, going by ``portrait``."""
    return portrait.knows_enough() or len(data.recent_turns) >= _MAX_TALK_TURNS


def check(draft: MentorDraft, data: MentorInput) -> dict[str, str]:
    """Problems worth one redraft, as name to instruction."""
    if draft.search and data.findings is None:
        return {}
    problems: dict[str, str] = {}
    text = draft.reply
    if not text.strip():
        problems["empty"] = "reply was empty. Write it."
    lays_out = draft.kind == "open" or (draft.kind == "talk" and len(_NAMED.findall(text)) >= 3)
    if lays_out and not draft.insisted and not may_open(draft.portrait, data):
        problems["too_early"] = (
            "You laid out directions before knowing them. Answer in one honest sentence, "
            "then say what you notice about them or ask about one real moment."
        )
    words = len(text.split())
    if words > _MAX_WORDS[draft.kind] * _SLACK:
        problems["too_long"] = f"{words} words; the limit is {_MAX_WORDS[draft.kind]}. Cut it."
    if draft.kind == "talk" and text.count("?") > 2:
        problems["too_many_questions"] = "Ask one question, the one that matters most."
    if len(_FIGURE.findall(text)) > _MAX_FIGURES:
        problems["figure_dump"] = "Too many figures. Keep the two or three that matter to them."
    said = " ".join([data.user_message, *(t.user_message or "" for t in data.recent_turns)])
    if any(
        _FIGURE.search(line) and "[" not in line and not _all_from_them(line, said)
        for line in text.splitlines()
    ):
        problems["uncited_figure"] = (
            "A sum or percentage has no source number. Cite the finding it came from, or "
            "leave the figure out."
        )
    return problems


def _all_from_them(line: str, said: str) -> bool:
    """True when every number in ``line`` was given by the person."""
    known = set(re.findall(r"\d+", re.sub(r"(\d)k\b", r"\g<1>000", said.replace(",", ""))))
    used = re.findall(r"\d+", re.sub(r"(\d)k\b", r"\g<1>000", line.replace(",", "")))
    return set(used) <= known
