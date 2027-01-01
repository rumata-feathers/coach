# The career-tree Explorer

Decided by the product owner on 2027-01-01. The coach first learns a little
about what the student wants, then mostly shows what exists, one branch at a
time. Overviews stay short. Depth appears only at a concrete job.

## Levels

| Level | Example | What the reply holds | Word limit | Looked up online |
|---|---|---|---|---|
| `meet` | first message, nothing known | one question about where they are now, tappable | 80 | no |
| `market` | "what is out there?" | 5 to 8 areas, one line each | 170 | no |
| `field` | finance | 5 to 8 branches | 170 | only if they ask for figures |
| `branch` | trading | 4 to 6 jobs | 150 | only if they ask for figures |
| `role` | quant trader | short job profile, next steps | 190 | yes |
| `apply` | Optiver internship | deadline, eligibility, steps, this week | 280 | yes |

The limits live in `LEVEL_RULES` (`models/explorer.py`). `Explorer.check` sends
a draft back once, then `fit_to_level` trims whatever is left.

Every overview must hold one way of working for yourself (`kind: own`) and one
lesser-known job (`kind: rare`); `Explorer.check` sends the draft back once if not.
Before this, six strangers who tapped "Creative and media" got lists that were
55% the same, and none offered working for yourself. `ChatResponse.more` tells
the screen to show a "Show me different ones" button.

## How a turn flows

1. The Understander reads `topic_level`, `topic_path` and `needs_facts`.
   `none` means the message is about the student, and the turn takes the
   existing cognition path.
2. Any other level goes to the `explore` node. The Navigator emits a
   `landscape_map` Directive that carries the level and path, and the session
   and user modelling calls are skipped. The Profiler still learns from the turn.
3. `role`, `apply` and figure requests run the Researcher (depth `focused`),
   then the Explorer, then the Critic with its own rubric
   (`critic_explorer.j2`), with one redraft.
4. The Supervisor runs on every turn, as before.

`ChatResponse` adds `options` (tappable) and `path` (the trail).

## Changes to SPEC_v2

- `landscape_map` is open from the first turn. SPEC_v2 §10 held it back until
  the student was understood, which made the coach question people who had asked
  for information.
- At most two of the last five replies may be only a question
  (`MAX_QUESTION_TURNS`).
- The 4 to 10 category bound holds at `market` and `field`. A branch may have 3.
- Exclusions are not listed to the student. No `landscape_maps` table is used:
  the path is stored in `turns.intent_packet` and the Directive's scope.
- The first-turn framing line is gone. The start screen says it instead.
