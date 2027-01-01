# The career atlas

Work towards v4, asked for by the product owner on 2027-01-01: a chat beside a lasting
map, where quality comes from how the system thinks and not from rules such as "4 to 6
ideas". We build several systems, run them on the same conversations, and keep
what works best. The page is `frontend/map/`, served at `/map/`, where `/` leads. The coach
with career lists (v2) is at `/v2`, the mentor (v3) at `/?mentor`.

## The shared map

`CareerMap` holds reasons (why something pulls or repels the person, with their own
words), and branches (areas, jobs, things to start), each tied to reasons. Agents share
this structure and do not pass prose along a chain. They send edits; code merges them:
nothing is deleted, invented quotes are dropped, and only the person's own words can turn
a branch down. There is no limit on how many branches there are.

## The systems (`atlas/systems.py`)

- **solo**: one call listens, maps and talks.
- **team**: listener, mapper, voice, and a devil's advocate who reads all of it and can send
  each one back once. Only the voice talks to the person.
- **scouts**: a companion answers at once. While the person reads, five scouts look through
  different lenses without seeing each other's work, and a sifter cuts and places what they bring.

- **backstage** (in use): the mentor answers at once. While the person reads, a mapper
  looks over the whole map and proposes the next branches, a devil's advocate attacks them
  and the mentor's reading, and the mapper settles what goes on the map. The advocate's note
  on the reply reaches the mentor before the next one.

The prompts share the same listening, branching and talking parts, and all agents use the
same model, so a test compares the systems and nothing else. In the product (`atlas/pipeline.py`) the
talker can look facts up first; the Critic reads those replies and the Supervisor reads all.
The map is saved with the newest turn, so there is no new table.

## The trial (`scripts/atlas_trial.py`)

Messages are fixed, so every system hears the same words. A judge on another model family
sees the conversations and final maps shuffled and unnamed, goes through the checks for each person,
and names each one's worst mistake. `team-advocate` runs the team without its advocate:
an agent stays only if leaving it out makes things worse.

First trial, 2027-01-01, four people, blind judge:

| System | Reply after | What it got wrong |
| --- | --- | --- |
| solo | 27 s | Long replies, many near-equal reasons, presses questions nobody answered |
| team | 42 s | Best thinking on one person, but 300 to 440 words a reply, and it nags |
| scouts | 12 s | Floods the map with near-copies |
| backstage | 18 s | Kept branches strong after the person corrected the reading |
| backstage without the advocate | 15 s | Threw its whole reading away on one "nah" |

The judge did not agree on a winner: team came first on one person, solo on another in a
reading that left two systems out. Backstage was picked for short replies and speed. The
advocate stays: without it the system ranked lower in both full readings.
