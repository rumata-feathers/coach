"""Facts: a figure reaches the student only when the cited page has it."""

from __future__ import annotations

import pytest

from career_coach.production.facts import numbers_in, unsupported, without
from career_coach.web.sources import source_kind, trust_rank

_PAGE = ["Trainees start on £28,000 to £32,500. Applications close 14 March 2027."]


def test_numbers_share_one_scale() -> None:
    assert numbers_in("30k, 30,000 and 1.2m") == {30_000, 1_200_000}
    assert numbers_in("£28-32k") == {28_000, 32_000}


@pytest.mark.parametrize(
    "reply",
    [
        "You start on £28k [1].",
        "You start on £28,000. [1] Nice work.",
        "It closes 14 March [1].",
        "You have 2 or 3 years.",
        "At 17 you can wait.",
        "From Year 11 the page lists a Level 3 course [1].",
        "You saved £600 already.",
        "I don't know the deadline, check here [1].",
    ],
)
def test_supported_or_harmless_sentences_pass(reply: str) -> None:
    assert unsupported(reply, _PAGE, "I'm 17 and saved £600") == []


@pytest.mark.parametrize(
    "reply",
    [
        "You start on £45k [1].",
        "You start on £28k.",
        "About 60% get in.",
        "It closes 20 April [1].",
        "Applications are open now.",
        "You start on £28k [4].",
    ],
)
def test_unsupported_sentences_are_found(reply: str) -> None:
    assert unsupported(reply, _PAGE, "") == [reply]


def test_cutting_leaves_the_rest_readable() -> None:
    reply = "It fits you. It pays £45k.\n\n- It pays £45k.\n\nStart small."
    assert without(reply, ["It pays £45k."]) == "It fits you.\n\nStart small."

    swapped = without(reply, ["It pays £45k."], instead="I don't know.")
    assert swapped == "It fits you. I don't know.\n\nStart small."


def test_official_pages_come_first() -> None:
    assert source_kind("https://www.gov.uk/x") == "official"
    assert source_kind("https://www.glassdoor.co.uk/x") == "ads or self-reported pay"
    assert trust_rank("https://www.bls.gov/x") < trust_rank("https://blog.example.com/x")
