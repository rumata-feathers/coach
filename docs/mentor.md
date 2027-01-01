# The mentor

Asked for by the product owner on 2027-01-01, to replace the menu-like coach: a
mentor you talk to. It gets to know you, tells you what it sees in you, and only
then opens up how much is out there. It runs at `/?mentor` beside the current
coach until the owner decides.

## How a turn works

    load portrait -> Mentor -> [search -> Mentor] -> Supervisor + [Critic] -> save

- **Mentor** (`agents/mentor.py`, `mentor_system.j2`): one model call writes the
  reply and updates the portrait. It asks for searches only when a reply needs
  pay, dates or entry rules, and is then called once more with the findings.
- **Portrait** (`models/mentor.py`): situation, what absorbs them, what they are
  good at, what drains them, what matters, limits, and our own hunches kept
  apart. The student can read it ("About you") and correct it in the chat.
  It is saved in `turns.intent_packet`, so there is no table change.
- **Career map** (`kb/career_map.yaml`): 415 routes, including own businesses and
  little-known jobs. Each reply sees a random 40% as food for thought.
- **Checks in code** (`check`): no directions before we know the person, length,
  questions per reply, figures without a source, too many figures. One redraft.
- **Critic** reads only replies that used search. **Supervisor** reads every one.

## When it may suggest anything

`Portrait.knows_enough`: their situation, what pulls them in, and two more of
good at / drains / matters / limits. It also opens up after five exchanges, or when
they ask again after being held off. A direct question always gets an honest
sentence in answer.

## What differs from SPEC.md

The separate understanding, profiling, debating and synthesising agents are not
used, and the memory tiers are the portrait plus the saved turns. That is why it
runs beside the coach and does not replace it without the owner's decision.
