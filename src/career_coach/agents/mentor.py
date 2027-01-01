"""Mentor: gets to know a person, says what it sees, then opens up the options.

One model call reads the portrait, the conversation and a random part of the
career map, and writes the reply and the updated portrait (docs/mentor.md).
When it needs figures it returns search queries and is called again with the
findings. Code checks each draft, above all that nothing is recommended before
we know the person, and sends a bad one back once.
"""

from __future__ import annotations

import logging
import re
from datetime import date
from uuid import UUID

from career_coach.agents.base import Agent
from career_coach.agents.explorer import cite
from career_coach.kb.career_map import sample_career_map
from career_coach.llm.factory import LLMFactory
from career_coach.models.mentor import (
    MentorDraft,
    MentorInput,
    MentorOutput,
    Portrait,
    ReplyKind,
)
from career_coach.production.facts import unsupported, without
from career_coach.web.sources import source_kind

logger = logging.getLogger("career_coach.agents.mentor")

_MAX_WORDS: dict[ReplyKind, int] = {"talk": 90, "open": 230, "deep": 260, "plan": 260}
_SLACK = 1.3  # models count words badly; only clear overruns are sent back
_MAX_TALK_TURNS = 6  # nobody should be questioned for longer than this
_MAX_IN_A_ROW = 3  # a fourth question running feels like an interview
_NAMED = re.compile(r"\*\*[^*]+\*\*")
_FILLER = re.compile(
    r"tell me more|how (?:does|did) that make you feel|anything else|does that make sense"
    r"|what do you think\?|how do you feel|sound (?:right|good|fair)\?",
    re.IGNORECASE,
)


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
        reply = draft.reply.strip()
        if not reply and not draft.search:
            reply = self.render_prompt("mentor_fallback.j2").strip()
        if data.findings is not None or not draft.search:
            out.removed = unsupported(reply, _texts(data), _said(data))
        if out.removed:
            logger.info("Cut %d unsupported sentence(s).", len(out.removed))
            unknown = self.render_prompt("mentor_unknown.j2", n=_page_to_check(out.removed, data))
            reply = without(reply, out.removed, instead=unknown.strip())
        sources = [f.citations[0] for f in data.findings or []]
        out.response_text, out.citations = cite(reply, sources)
        out.kind = draft.kind
        out.question = draft.question
        portrait = draft.portrait if draft.portrait != Portrait() else data.portrait
        added = [] if draft.forget_added else data.portrait.added
        out.portrait = portrait.model_copy(update={"added": added})
        out.search = draft.search[:3] if data.findings is None else []
        out.failures = list(problems)
        return out

    async def _attempt(
        self, data: MentorInput, user_id: UUID | None
    ) -> tuple[MentorDraft, MentorOutput]:
        def fallback() -> MentorDraft:
            return MentorDraft(reply=self.render_prompt("mentor_fallback.j2").strip())

        missing = [] if _asked_enough(data) else data.portrait.missing()
        result = await self.run_structured(
            system_template="mentor_system.j2",
            user_template="mentor_user.j2",
            context={
                "career_map": sample_career_map(),
                "words": _MAX_WORDS,
                "current_date": date.today().isoformat(),
                "opening": self.opening(),
                "portrait": data.portrait.model_dump(exclude={"added"}),
                "added": data.portrait.added,
                "just_added": data.just_added,
                "missing": missing,
                "kinds": [source_kind(f.citations[0].url or "") for f in data.findings or []],
                "recent_turns": data.recent_turns,
                "user_message": data.user_message,
                "findings": data.findings,
                "feedback": data.feedback,
            },
            output_model=MentorDraft,
            fallback=fallback,
            user_id=user_id,
            log_input={"missing": missing, "findings": len(data.findings or [])},
        )
        return result.value, MentorOutput(
            response_text="",
            kind=result.value.kind,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            fallback_reason=result.fallback_reason,
        )


# ------------------------------------------------------------------ pure helpers


def _asked_enough(data: MentorInput) -> bool:
    return len(data.recent_turns) >= _MAX_TALK_TURNS


def _really_asked(draft: MentorDraft, data: MentorInput) -> bool:
    """True when the words the mentor quotes as their request are really theirs."""
    said = " ".join([*(t.user_message or "" for t in data.recent_turns), data.user_message])
    quote = _letters(draft.asked_with)
    return bool(quote) and quote in _letters(said)


def _letters(text: str) -> str:
    return "".join(c for c in text.lower() if c.isalnum())


def _asked_in_a_row(data: MentorInput) -> int:
    """How many of our latest replies, without a break, asked something."""
    count = 0
    for turn in reversed(data.recent_turns):
        if "?" not in (turn.assistant_message or ""):
            break
        count += 1
    return count


def _said(data: MentorInput) -> str:
    """Everything the person has told us in this chat and before it."""
    notes = [n for part in data.portrait.model_dump().values() for n in part]
    earlier = [t.user_message or "" for t in data.recent_turns]
    return " ".join([*notes, *earlier, data.user_message])


def _page_to_check(removed: list[str], data: MentorInput) -> int | None:
    """The page a cut sentence pointed to, or the most trustworthy one we have."""
    count = len(data.findings or [])
    cited = [int(n) for text in removed for n in re.findall(r"\[(\d+)\]", text)]
    return next((n for n in cited if 1 <= n <= count), 1 if count else None)


def _texts(data: MentorInput) -> list[str]:
    return [f.claim for f in data.findings or []]


def check(draft: MentorDraft, data: MentorInput) -> dict[str, str]:
    """Problems worth one redraft, as name to instruction."""
    if draft.search and data.findings is None:
        return {}
    if draft.kind == "deep" and data.findings is None:
        return {
            "not_looked_up": "You went deep on a job without looking it up. Put 1 to 3 queries "
            "in search for what it pays and how people get in where they live, and leave reply "
            "empty."
        }
    problems: dict[str, str] = {}
    text = draft.reply
    if not text.strip():
        problems["empty"] = "reply was empty. Write it."
    words = len(text.split())
    if words > _MAX_WORDS[draft.kind] * _SLACK:
        problems["too_long"] = f"{words} words; the limit is {_MAX_WORDS[draft.kind]}. Cut it."
    problems |= _check_question(draft, data)
    problems |= _check_directions(draft, data)
    loose = unsupported(text, _texts(data), _said(data))
    if loose:
        problems["unsupported_fact"] = (
            "These sentences state a figure or date that the page they cite does not have, or "
            "cite nothing: " + " | ".join(loose) + ". Use what the finding says, or say you "
            "don't know and point to the page to check."
        )
    return problems


def _check_question(draft: MentorDraft, data: MentorInput) -> dict[str, str]:
    """A question must be able to change something, or it is not asked."""
    asked = draft.reply.count("?")
    if not asked:
        return {}
    question = draft.question
    if _FILLER.search(draft.reply) or question is None or not question.leads_somewhere():
        return {
            "idle_question": "The question changes nothing, whatever they answer. Drop it and end "
            "on what you see, or ask one whose answers would lead you to different directions."
        }
    if draft.kind == "talk" and asked > 1:
        return {"too_many_questions": "Ask one question, the one that matters most."}
    about_them = question.missing not in ("decision", "pick", "offer")
    if question.missing not in ("pick", "offer") and _asked_in_a_row(data) >= _MAX_IN_A_ROW:
        return {
            "interrogation": "You have asked them something in each of your last replies. Give "
            "this time, and end without a question. If they are deciding something, take a "
            "position: what you would do, the one thing to find out first, and what would "
            "change your mind. Otherwise answer what they asked, or tell them what you see."
        }
    missing = draft.portrait.missing()
    if question.missing == "offer" and missing and not _asked_enough(data):
        return {
            "hollow_offer": f"You offered directions but still lack {', '.join(missing)}, so you "
            "could not deliver if they say yes. Ask for that instead, or end without an offer."
        }
    if about_them and not draft.portrait.missing() and draft.kind == "talk":
        return {
            "enough_known": "You know enough about them. Stop asking and open up directions, or "
            "answer what they asked."
        }
    return {}


def _check_directions(draft: MentorDraft, data: MentorInput) -> dict[str, str]:
    """Nothing is laid out too early, and what is laid out is wide."""
    named = len(_NAMED.findall(draft.reply))
    if draft.kind != "open" and not (draft.kind == "talk" and named >= 3):
        return {}
    if not _really_asked(draft, data) and not draft.insisted:
        return {
            "not_asked": "They have not asked for ideas. Answer what they said, tell them what you "
            "see in them, and at most offer in one sentence to show what is out there."
        }
    missing = draft.portrait.missing()
    if missing and not draft.insisted and not _asked_enough(data):
        return {
            "too_early": f"You laid out directions without knowing {', '.join(missing)}. Give a "
            "quick taste in one sentence at most, without a list, and say what you still need "
            "to know."
        }
    kinds = {d.kind for d in draft.directions}
    if not 4 <= len(draft.directions) <= 6 or named > 6 or not {"own", "rare"} <= kinds:
        return {
            "narrow": "Lay out 4 to 6 different directions, at least one building something of "
            "their own and one few people have heard of, and list them all in directions."
        }
    return {}
