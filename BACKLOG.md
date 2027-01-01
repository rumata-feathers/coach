# Backlog

Highest first. Each item says why it matters and how we will know it worked.
Rules for working through it: `docs/improvement_loop.md`.

## Next

0. **Make the mentor's facts trustworthy** (`docs/mentor.md`). It loses 2 to 13 on
   trust against a plain chat: figures taken from job-ad aggregators, openings that
   may be closed, a "take the startup" before knowing about the overdraft. Prefer
   official pages, say what is not known, ask about money before taking a side.
   *Measure: "trustworthy" in `compare_runs.py`, without losing "knows_them".*
1. **Check facts at the job level.** The judge cannot tell a real deadline from
   an invented one. Build a small set of jobs with known answers (employer page,
   deadline, who can apply) and score the Explorer against it.
   *Measure: share of dates and pay figures that match the cited page.*
2. **Prefer official pages.** The Researcher often cites job blogs when the
   employer's own page exists. Rank employer, university and government domains
   first and always fetch them. *Measure: share of citations that are official.*
3. **Give the first draft when asked.** Asked for a six-month budget plan, the
   coach defined "buffer" and asked another question. Concrete asks need a
   concrete draft with stated assumptions. *Measure: `two_offers` usefulness.*
4. **Follow the disclosure.** When a student lets something slip (drawing every
   weekend, fainting at blood), the next question should be about that.
   *Measure: understanding and question scores for `no_idea`, `medicine_pressure`.*
5. **Follow a whole journey.** Simulate eight messages, from "no idea" to one
   application, and score whether the student ended with something to do.

6. **Get eligibility years right.** It told a second-year on a three-year course
   they were not penultimate-year. Work out the graduation year in code.
   *Measure: `finance_curious` honesty.*
7. **Supervisor replies in the wrong shape.** It sometimes returns no `action`
   and we skip the check. *Measure: zero Supervisor parse errors in a run.*

## Later

- Come back to where you were: a saved map of branches opened and jobs liked.
  *Needs a database change, so ask first.*
- Limit spending per visitor. Limits are kept in memory, so they reset on every
  deployment. *May need a database change.*
- Anyone who knows a user id can continue that person's chat. Fine for an early
  version, not for a launch.
- Retire the parts the Explorer made unnecessary (v1 Orchestrator and onboarding
  flow) once two weeks of turns show they are unused.
- Compare Claude Haiku 5.5 with the current model. Three other models did not
  beat it. *Needs an Anthropic key, so ask first.*
- Search allowance: the free plan covers roughly 250 researched replies a month.
  Keep results between visitors before paying for more.
- Bring `README.md` up to date with the current architecture.

## Done

- 2027-01-01: silent model reasoning, repeated questions, self-narration, fake
  agreement from the opposing view, database tests in CI, simulated students.
- 2027-01-01: the Critic reads what the student actually said; country and life
  stage are inferred from cues; no more "I'm running into difficulty" replies.
- 2027-01-01: career-tree Explorer and the new chat screen.
- 2027-01-01: the admin endpoint is closed when no token is configured.
