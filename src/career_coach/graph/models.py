"""Typed contracts for the shared job graph."""

from __future__ import annotations

import re
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field

NodeKind = Literal["tag", "area", "job", "own"]
WorkKind = Literal["area", "job", "own"]
Relation = Literal["holds", "gives"]


def name_key(name: str) -> str:
    """The form a name is looked up by, so case and punctuation do not matter."""
    return re.sub(r"[\W_]+", "-", name.lower()).strip("-")


class Offered(BaseModel):
    """A branch somebody's map found. Names only: nothing written about the person."""

    name: str
    kind: WorkKind
    parent: str = Field(default="", description="Name of the area it belongs to.")
    tags: list[str] = Field(default_factory=list, description="What this work gives people.")


class Related(BaseModel):
    """Work the graph links to a name that was asked about."""

    name: str
    kind: WorkKind
    about: str = ""
    tags: list[str] = Field(default_factory=list)
    start: str = Field(..., description="The name asked about that led here.")
    through: str = Field(default="", description="The idea in between; empty for a direct link.")


class Nearby(BaseModel):
    """A stored idea close in meaning to one that waits for the check."""

    name: str
    kind: NodeKind


class Candidate(BaseModel):
    """An idea waiting for the check, with what the graph already has close to it."""

    name: str
    kind: NodeKind
    near: list[Nearby] = Field(default_factory=list)


class CandidateLink(BaseModel):
    """A link waiting for the check, between two names."""

    source: str
    target: str
    relation: Relation


class GraphCheckInput(BaseModel):
    """What the checker reads. It never sees the conversation."""

    ideas: list[Candidate]
    links: list[CandidateLink]


class Ruling(BaseModel):
    """The checker's verdict on one idea."""

    n: int
    personal: bool = Field(default=False, description="The given name tells about one person.")
    verdict: Literal["new", "same", "drop"] = "drop"
    name: str = ""
    about: str = ""
    same_as: str = ""


class LinkRuling(BaseModel):
    """The checker's verdict on one link."""

    n: int
    true: bool = False


class GraphCheckOutput(BaseModel):
    """Everything left out of the answer counts as refused."""

    ideas: list[Ruling] = Field(default_factory=list)
    links: list[LinkRuling] = Field(default_factory=list)


class CheckedIdea(BaseModel):
    """An idea that passed, ready to store."""

    name: str
    kind: NodeKind
    about: str = ""
    same_as: str = Field(default="", description="Name of the stored idea it repeats.")
    embedding: list[float] = Field(default_factory=list)


class CheckedLink(BaseModel):
    """A link that passed, between two checked names."""

    source: str
    target: str
    relation: Relation


class KnownName(BaseModel):
    """A name the graph already has."""

    node_id: UUID
    name: str
    kind: NodeKind
