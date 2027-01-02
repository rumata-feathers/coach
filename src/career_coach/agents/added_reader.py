"""Takes short notes from a CV, a LinkedIn export or anything else a person adds.

Only the notes are kept. Contact details are removed in code as well, because a
prompt alone is not a guarantee.
"""

from __future__ import annotations

import re
from uuid import UUID

from career_coach.agents.base import Agent
from career_coach.llm.factory import LLMFactory
from career_coach.models.mentor import AddedNotes

_CONTACT = re.compile(r"\S+@\S+|(?:https?://|www\.)\S+|\b\S+\.(?:com|org|net|io|me|co\.uk)/\S*")

_PHONE = re.compile(r"\+?(?:\d[\s().-]{0,2}){9,}")  # a span of years has eight digits


class AddedReader(Agent):
    """Reads one document and returns notes about the person."""

    def __init__(self, factory: LLMFactory) -> None:
        """Bind to the ``added_reader`` model config."""
        super().__init__("added_reader", factory)

    async def run(self, text: str, *, user_id: UUID | None = None) -> AddedNotes | None:
        """Notes from ``text``; None when the model could not read it."""
        result = await self.run_structured(
            system_template="added_reader_system.j2",
            user_template="added_reader_user.j2",
            context={"text": text.replace("</document>", "")},
            output_model=AddedNotes,
            fallback=AddedNotes,
            user_id=user_id,
            log_input={"chars": len(text)},
        )
        if result.fallback_reason is not None:
            return None
        found = result.value
        if found.kind == "unusable":
            return AddedNotes(kind=found.kind)
        notes, labels = ([_clean(n) for n in kept] for kept in (found.notes, found.labels))
        return AddedNotes(kind=found.kind, notes=notes, labels=labels)

    def message(self, added: AddedNotes) -> str:
        """What the chat shows as the person's message for this."""
        return self.render_prompt("added_message.j2", kind=added.kind).strip()


def _clean(note: str) -> str:
    return re.sub(r"\s{2,}", " ", _PHONE.sub(" ", _CONTACT.sub("", note))).strip(" ,;")
