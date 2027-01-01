# The improvement loop

How Claude works on the coach while nobody is watching. One run is one
improvement, finished.

## A run

1. **Check the live site.** `/health`, then runtime errors since the last run.
   A live fault goes to the top of the backlog.
2. **Pick one item** from `BACKLOG.md`, highest first. Write down what should
   get better and which number will show it.
3. **Build it** with tests. Prompts stay in `config/prompts`.
4. **Measure** on a local database:
   `uv run python scripts/run_simulation.py --label <name>`
   (six students, four messages each, about $0.10 and three minutes). Compare
   with the current code, run the same day. Four to six conversations are noisy:
   differences under about 0.3 mean nothing. When in doubt, add `--repeat 2`.
5. **Read the transcripts**, not only the score. The judge misses wrong facts
   and likes long answers. Check one dated or priced claim against its source.
6. **Open a pull request.** Merge it when CI passes and nothing got worse.
   Then check the live site again.
7. **Write it down**: a row in the table below, the backlog updated with what
   was learned, including new ideas.

## What Claude may not do alone

Ask the owner first about database changes, anything that adds a cost, and big
changes of product direction. Never run tests or simulations against the
production database, and never put real conversations in this repository.

## When to stop

If three runs in a row bring no measurable gain, stop tuning prompts. Say so,
and propose a different kind of work.

## Scores

Average of six judge scores, 1 to 5. Students marked (4) are the first four
personas only, so compare like with like.

| Date | Version | Score | Median reply | Cost per reply | Notes |
|---|---|---|---|---|---|
| 2027-01-01 | December version (4) | 3.73 | 47.7 s | $0.0195 | 19 fallbacks in 16 turns |
| 2027-01-01 | Reliability fixes (4) | 4.15 | 21.1 s | $0.0067 | live as PR 4 |
| 2027-01-01 | Reliability fixes (6) | 3.93 | 18.8 s | $0.0065 | same code, two more students; slowest reply 80 s |
| 2027-01-01 | Explorer, before the Critic fix (6) | 3.26 | 13.9 s | $0.0042 | Critic rejected good drafts: it never saw the student's own words |
| 2027-01-01 | Explorer (6) | 3.93 | 12.9 s | $0.0043 | slowest reply 37 s; level on quality, so it ships on speed, cost and the tree |
