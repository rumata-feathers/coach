# TASKS — v2 Milestone A: "know the person"

Supersedes the order in `TASKS_v2.md` for this milestone (see `docs/v2_review.md` §3 for why). `SPEC_v2.md` remains the contract except where §3 of the review amends it. Each task is one commit.

Milestone B ("map the world": World Modeler, Landscape Mapper, SearchProvider, Synthesizer rewrite, recovery probes, KB Curator, UI) follows `TASKS_v2.md` Tasks 3, 7, 9–11, 13–15.

---

### A1 — Foundation: migration 008, cognition types, context slicing, shared structured runner
- `migrations/008_v2_cognition.sql`: `user_views`, `directives`, `re_examination_cards`, `audit_findings`, `checkpoints`; v2 columns on `turns`; `sessions.mode`. (World/landscape/recovery tables come with Milestone B.)
- `models/cognition.py`: `Coverage`, `CompletenessVector` (7 dims), `UserState`, `OpenQuestion`, `Correction`, `Contradiction`, `UserView`, `SessionTheory`, `ReExaminationCard`, `AuditFinding`.
- `models/directive.py`: `VoiceConstraints`, `DirectiveScope`, `ContextSlice`, `Directive`.
- `cognition/context_slicing.py`: `Consumer` enum + `context_slice_for()` per spec §8 (+ Elicitor/Checkpointer get `user_state`).
- `cognition/repo.py`: insert/latest for user views, directives, checkpoints, cards, findings.
- `Agent.run_structured()` in `agents/base.py`.
- Tests: model round-trips, slicing per consumer, repo round-trips (DB-gated).

### A2 — Session Theorist
- Prompt `session_theorist.j2` (system + per-turn), agent, `config/models.yaml` entry (utility tier, thinking on).
- Fallback: previous theory with confidence lowered (never invents a confident read).
- Tests with `MockLLMClient`: parse, retry, fallback, confusion-flag property.

### A3 — User Modeler (per-turn + periodic audit)
- Per-turn: completeness vector + `UserState` (ToM) + open-question queue from facts, hypotheses, recent turns.
- Periodic (session start, every 10 turns, off critical path): audit → `audit_findings`.
- Tests as A2.

### A4 — Navigator + cognition node in the turn graph
- `cognition/navigator.py`: deterministic rules (spec §4.5 steps 1–3, 5–7; step 4 → `calibrated_partial`/`elicit` in Milestone A). Rationale string from the rule that fired.
- Turn graph: `understander → cognition (theorist ∥ modeler) → navigator → route by move`. `answer_grounded` → Coach (Flow B), `deliberate` → Flow C, `elicit`/`checkpoint` → new nodes (stubs routed to Coach until A5), `calibrated_partial` → Coach.
- Persist `directives`, `user_views`, turn columns. Setting `COGNITION_ENABLED` (default on) keeps v1 routing available.
- Tests: Navigator rule table, pipeline routing with mocks.

### Gate — replay v1 conversations through cognition
- `scripts/replay_cognition.py`: for a user/session (or all non-test users), re-run Understander + cognition on each logged turn and print the Directive table. Needs prod DB read access + HF token; run by Georgy.
- Do not tune producers until Directives look right on real transcripts.

### A5 — Elicitor + Checkpointer
- Producers with their prompts; deterministic pre-checks (`multiple_questions`, `premature_advice`, `committee_voice`) with one retry.
- Checkpoint rows persisted; `turns_since_checkpoint` maintained.

### A6 — Coach voice + calibrated partial
- Coach prompt takes the Directive (move, voice constraints, gaps, carried question); P1 rigid ≥2-facts rule replaced by move-conditioned guidance.
- `committee_voice` regex pre-check on all producers.

### A7 — Live progress trace
- SSE events per cognition/production step on `/chat` (reuses the existing SSE keepalive stream).
