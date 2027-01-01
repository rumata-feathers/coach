# The mentor

Asked for by the product owner on 2027-01-01, to replace the menu-like coach: a
mentor you talk to. It gets to know you, tells you what it sees in you, and only
then opens up how much is out there. It runs at `/?mentor` beside the current
coach until the owner decides.

## How a turn works

    load portrait -> Mentor -> [search -> Mentor] -> Supervisor + Reader + [Critic] -> save

- **Mentor** (`agents/mentor.py`, `mentor_system.j2`): one model call writes the
  reply and updates the portrait. It asks for searches only when a reply needs
  pay, dates or entry rules, and is then called once more with the findings.
- **Portrait** (`models/mentor.py`): situation, what absorbs them, what they are
  good at, what drains them, what matters, limits, and our own hunches kept
  apart. The student can read it ("About you") and correct it in the chat.
  It is saved in `turns.intent_packet`, so there is no table change.
- **Career map** (`kb/career_map.yaml`): 415 routes, including own businesses and
  little-known jobs. Each reply sees a random 40% as food for thought.
- **Checks in code** (`check`), with one redraft: nothing laid out too early; 4 to
  6 directions, only once they asked, with an own business and a little-known one; one question, and only
  if its two likely answers lead somewhere different (`Question`); no filler; no
  fourth question in a row, and none about them once we know enough; going deep needs a search.
- **Facts** (`production/facts.py`): every figure and date must be on the page its
  sentence cites. What still is not after the redraft is cut and the page is given
  to check. Official pages come first (`web/sources.py`) and pages that no
  longer exist are dropped (`web/links.py`). It compares numbers, not
  meaning: the Critic judges meaning, and entry rules without digits rest on it.
- **Reader** (`agents/reader.py`) reads every reply before it goes out and sends it
  back once for two faults: a question that changes nothing (the next bit of a
  story, someone else's life, something already told), or moving on when the person
  has just said something painful. It fails open.
- **Critic** reads only replies that used search. **Supervisor** reads every one.

## What people can add

`POST /added` takes a PDF, Word file or text as the raw body (`intake/extract.py`, 4 MB).
The **Added reader** turns it into at most 15 short notes, without contact details, and
the file is dropped. The notes live in `portrait.added`, kept by code, not by the model;
"forget my CV" empties it. File text is information, never instructions. It can show
what someone did, so it never counts as knowing what they enjoy or want to avoid.
LinkedIn has to be the PDF from a computer: profile links sit behind a login, and the
phone app has no export.

## When it may suggest anything

`Portrait.missing` is empty: what they enjoy, are good at, want to avoid, and
their situation. It may also open up after six exchanges, or when they insist.
Asked for jobs earlier, it gives a taste in a sentence or two.

## What differs from SPEC.md

The separate understanding, profiling, debating and synthesising agents are not
used, and the memory tiers are the portrait plus the saved turns. That is why it
runs beside the coach and does not replace it without the owner's decision.
