# v2 review — structure, prompts, and what current multi-agent research changes (Dec 2026)

This review was written before building v2. It covers three things: a pass over the v1 agent structure and prompts, a check of `SPEC_v2.md` against current findings on multi-agent LLM systems, and the changes that follow for the build. `SPEC_v2.md` stays the contract. Where this document amends it, `TASKS_v2_milestone_a.md` records the amendment.

Product framing for this round: **a coach that helps students and young people understand themselves.** Self-understanding comes first, career mapping second. That is why Milestone A is the cognition half of v2.

---

## 1. What the v1 code and prompts actually do

**Structure.** Twelve agents, each a proper module with typed I/O and a Jinja prompt, wired as a LangGraph `StateGraph`. That holds up. The weak points are these:

| # | Finding | Where | Effect |
|---|---|---|---|
| S1 | Routing is a fact-count threshold: `decide` plus 5 or more facts goes straight to Flow C | `agents/orchestrator.py` | The "premature advice" failure mode is built into the router. Nothing can say "enough facts, not enough understanding". |
| S2 | Every agent re-implements parse, retry, fallback and log (about 60 lines each) | `agents/*.py` | Bugs hide in the copies. For example, `Hypothesis.id` crashed Flow C for any user with a hypothesis (fixed in PR #2). |
| S3 | Each prompt is one `user` message holding role, rules, schema and context together | every `config/prompts/*.j2` | Instruction priority is weak, and no stable prefix is cached by providers that support caching. |
| S4 | `session_theory` is a free-text field written by the Understander as a side job | `understander.j2` | There is no typed model of what the conversation is about, so nothing can detect confusion. |
| S5 | The user model is facts plus hypotheses, with no notion of what we haven't asked | `memory/*` | The system can't know it is missing values, constraints or today's driver. |

**Prompts.**

| # | Finding | Where | Effect |
|---|---|---|---|
| P1 | "You MUST reference at least 2 facts or hypotheses" is a hard rule | `coach.j2` rule 1 | The model name-drops facts to pass the Critic. This reads as generic, and the rule pushes toward giving advice on every turn. |
| P2 | The Synthesizer is fed headed sections ("## Coach's analysis", "## Devil's Advocate") | `synthesizer.j2` | The model mirrors that structure, which is the root cause of committee voice. |
| P3 | No prompt tells the model what kind of turn this is, such as asking, answering or reflecting back | all producers | Every turn defaults to "give a useful answer". |
| P4 | Rules are mostly "MUST" or "NEVER" lists with no examples of good and bad output | `coach.j2`, `critic.j2` | Brittle with smaller open models. Current guidance favors heuristics plus one contrasting example over long rule lists. |
| P5 | The Critic sees hypotheses and is asked to judge grounding in them | `critic.j2` | The spec's slicing table (§8) says the Critic should not see hypotheses. That is right: it stops the Critic from rewarding name-dropping. |

---

## 2. What current research says, and how it applies

Sources are listed at the end. Six findings bear directly on this design.

1. **A single well-prompted agent often matches a homogeneous multi-agent workflow.** ICLR 2026 work found a single multi-turn agent matched multi-agent workflows across seven benchmarks. Anthropic's multi-agent research system shows where multi-agent setups do win: breadth-first, parallelisable work that overflows one context window, at about 15x the tokens of chat.
   → Coaching cognition is **not** parallelisable research. It is sequential, shared-context reasoning about one person. Keep v2's agents as separate modules with separate contracts, because that is what makes them testable and swappable. Do not multiply LLM calls on the critical path. Merge or skip where an agent adds no distinct capability.

2. **Error cascades are the main failure of sequential pipelines.** One agent's hallucination becomes the next agent's premise.
   → Each cognition output carries a confidence. The Navigator's hard rules are deterministic Python. On any cognition failure, the Directive falls back to `elicit`, the safe move, never to a confident answer.

3. **Share selectively and bound memory.** Agents that get full transcripts reprocess noise and cost more.
   → `context_slice_for()` (spec §8) is the right idea and is built in Task 1. Recent turns are capped, and the UserView is a consolidated snapshot, not a log.

4. **Route selectively and parallelise what is independent.** Sequential pipelines add latency per agent.
   → The Session Theorist and User Modeler both need only the loaded context and the intent, so they **run in parallel**. The Navigator's rule path makes no LLM call. With the Understander that leaves 2 LLM calls on the critical path, down from the spec's 4–5, before the producer runs. The periodic User Modeler audit runs off the critical path.

5. **Explicit theory-of-mind reasoning before replying improves social and goal outcomes.** In ToMA (ACL Findings 2026), the model first writes hypotheses about the partner's beliefs, desires, intentions and emotions, then replies conditioned on them. Gains grow over longer conversations, intentions matter more than emotions, and rapport is tracked as a goal in its own right. Even prompt-only mental-state reasoning helps.
   → The User Modeler emits a per-turn **`UserState`** with `believes`, `wants`, `intends` and `feels`, each with confidence, alongside the completeness vector. The Elicitor and Checkpointer condition on it. This is the "almost a therapist" quality Georgy asked for in May: the coach shows it has understood *why* the user is asking.

6. **Aggregation quality decides output quality, and evaluation should start small and realistic.** A weaker model with a strong aggregator beats a stronger model with a weak one. Twenty realistic cases catch large effects. LLM-judge rubrics with a single score work best, and human reading still catches what judges miss.
   → The Synthesizer rewrite (anti-committee voice) stays high priority in Milestone B. The v2 gate becomes concrete: replay real v1 conversations through cognition, plus a small simulated-student set, and read the Directives.

---

## 3. Changes to the v2 plan

| Change | Why | Spec impact |
|---|---|---|
| Session Theorist ∥ User Modeler, then a rule-based Navigator | Findings 1, 2, 4 | Amends §2, where cognition was "sequential" and the Navigator used an LLM for steps 4–7. The Navigator LLM tie-break is deferred until the gate shows it is needed. |
| `UserState` (believes, wants, intends, feels) added to `UserView` | Finding 5 | Additive to §4.3 |
| Completeness dimensions widened for self-discovery: `interests_energy` (what gives or drains energy) and `strengths_evidence` (what they're good at, with evidence) | New product framing | Additive to §4.3. Five dimensions become seven. |
| Cognition failure produces an `elicit` Directive, logged with `fallback_reason` | Finding 2 | Additive to §4.5 |
| Shared `Agent.run_structured()` for parse, retry, fallback and log | S2 | Implementation only |
| New prompts use a stable system prompt plus a per-turn user message, with one good and one bad example each | S3, P4 | Implementation only |
| Elicit and checkpoint replies go through deterministic Critic pre-checks (one question, no advice verbs, no committee voice) before any LLM Critic | Cheap and reliable | Implements part of §6 early |
| Migration numbered `008`, not `005` | 005–007 already exist | Amends §7 |
| `landscape_map`, `deliberate` gating, World Modeler, recovery probes and the KB Curator move to Milestone B | Self-discovery first | The Navigator never emits `landscape_map` in Milestone A. A `decide` that needs breadth gets `calibrated_partial` or `elicit`. |

Unchanged: the two invariants (cognition writes no prose, production picks no moves), full-snapshot storage, the Coach and Researcher modes, the checkpoint trigger rules, the 5-turn minimum gap, and provider-agnostic adapters.

---

## Sources

- Anthropic, "How we built our multi-agent research system": https://www.anthropic.com/engineering/multi-agent-research-system
- Anthropic, "Effective context engineering for AI agents": https://www.anthropic.com/engineering/effective-context-engineering-for-ai-agents
- "Fourteen papers, three ways to break: ICLR 2026's multi-agent failure playbook" (summary of ICLR 2026 papers, including "Rethinking the Value of Multi-Agent Workflow"): https://swarmsignal.net/iclr-multi-agent-failures/
- "Infusing Theory of Mind into Socially Intelligent LLM Agents" (ToMA), ACL Findings 2026: https://arxiv.org/abs/2509.22887
- LangChain, "How and when to build multi-agent systems": https://blog.langchain.com/how-and-when-to-build-multi-agent-systems

## 4. Replay gate tuning (2026-12-11)

Replay of 8 prod sessions / 55 turns (`scripts/replay_cognition.py`; notes in the project files under `v2-replay/`). Moves: elicit 25, answer_grounded 17, checkpoint 6, calibrated_partial 5, deliberate 2. Quality eval 18/20 (Critic 8/10 with two false rejects, Coach 10/10).

| Finding | Change |
|---|---|
| Re-examination cards on 25% of turns, mostly ambivalence or topic changes | User Modeler prompt defines a contradiction as two stated facts that cannot both hold, lists what is not one, and keeps at most one new contradiction per turn (also enforced in `merge_view`) |
| Explicit asks (a salary chart, 4–5 times) lost to cards and elicitation | Session Theorist emits `unmet_request`; Navigator rule 2b delivers it before cards, core elicitation and the interval checkpoint (`deliberate` for research/decision asks, else `answer_grounded`) |
| `checkpoint_confusion` fired on coach misses | Coach misses go to `coach_miss_signals`, which do not count toward the confusion flag |
| User Modeler JSON failed on 23/55 first attempts | Tried thinking off at 3000 tokens: worse (42/55 fallbacks, truncated at `finish_reason=length`, so the provider still reasons out of sight). Now thinking on with max_tokens 9000 |
| `interests_energy` never reached sufficient | Prompt states what sufficient means for it |

Replay v3 (thinking on, 9000 tokens): User Modeler fallbacks 3/55, but `unmet_request` fired on 45/55 turns and `explicit_research` sent 21 turns to `deliberate`, while new contradictions dropped to 0. Follow-up: `unmet_request` is limited to concrete deliverables that the latest message still asks for; only `research` asks go to `deliberate`; identity facts that cannot both be true count as contradictions again; token caps raised (modeler 12000, theorist 8000).

Replay v4 (d0da488): `unmet_request` on 29/55 turns, nearly all real deliverables the v1 replies missed; 3 new contradictions, all on the one genuine identity clash; modeler fallbacks 3, theorist 0. Follow-up: off-scope asks (a jam recipe) are excluded from `unmet_request`, and an unmet request now defers the confusion checkpoint too.

Not changed yet: the v1 Critic false rejects (`critic_01`, `critic_02`), and per-turn latency (~1 min when the replay runs sequentially). Re-run the replay after this change to confirm.
