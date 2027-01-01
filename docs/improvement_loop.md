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
| 2027-01-01 | Ask first, wider lists (6) | 3.92 | 10.3 s | $0.0039 | level on quality; every list now has own-business and lesser-known options |
| 2027-01-01 | Coach, eight students, six messages each | 3.83 | 12.1 s | $0.0039 | new, longer test; not comparable with the rows above |
| 2027-01-01 | Mentor, first version (8 x 6) | 4.38 | 7.5 s | $0.0020 | beats the coach 12 to 4 blind |
| 2027-01-01 | Mentor, fewer figures, opens up sooner (8 x 6) | 4.50 | 7.8 s | $0.0021 | level with a plain Kimi K3.1 Pro chat, 8 to 8 |
| 2027-01-01 | Plain chat, Kimi K3.1 Pro (8 x 6) | 4.31 | 7.2 s | $0.0148 | the bar; not Opus, which needs a key |

Blind comparison (`scripts/compare_runs.py`, 16 judgements, order swapped):
against the plain chat the mentor wins on knowing the person (12 to 4), telling
them something about themselves (13 to 2) and feeling like a person (10 to 4), and loses
badly on trustworthy facts (2 to 13). That is the next thing to fix.

### Which model writes the replies (2027-01-01)

Six students each, run side by side. Only the agents that write or research were
switched; the small routing and checking agents stayed on Qwen3.8-27B.

| Model | Score | Median reply | Cost per reply |
|---|---|---|---|
| DeepSeek-V4.1-Flash (in use) | 3.94 | 11.5 s | $0.0031 |
| Kimi-K3.1-Pro | 3.88 | 10.2 s | $0.0111 |
| DeepSeek-V4.1-Flash-1214 | 3.71 | 8.5 s | $0.0030 |
| MiniMax-M3.1-Flash | 3.32 | 9.1 s | $0.0037 |

One or two turns per run were lost to search rate limits, which hit all four.
Nothing beat the current model by more than noise. Claude Haiku 5.5 is untested:
there is no Anthropic key here.

## Money spent on runs

2027-01-01: about $4.10 in estimated model cost. Searches use Tavily's free plan (1,000 a month);
one researched reply uses up to four.

## Searches in test conversations

`run_simulation.py` answers searches from `saved_searches.jsonl` in its output folder, so
testing cannot use up the live coach's allowance. `--live-search` spends real searches
and saves what they find. The file holds other people's page text: it stays out of the
repository, with a copy in the project files under `simulation/`.

## Spending cap

Testing may spend $1 a day (UTC), model calls and searches together. Every eval script and
the live test batteries call `cap_spending()`, which counts each real call and stops the
program at the cap. `uv run python scripts/spend.py` shows the last days and how much
search allowance is left. Hugging Face offers no way to read the credit balance with the
coach's token, so that one has to be watched through this estimate.
