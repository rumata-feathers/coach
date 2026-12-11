-- 008_v2_cognition.sql — v2 Milestone A: cognition layer state.
--
-- SPEC_v2.md §7 (numbered 005 there; 005–007 were taken by v1 follow-ups).
-- Milestone A tables only. world_views, landscape_maps and recovery_probes
-- arrive with Milestone B. Backward compatible: nothing is dropped or renamed.

CREATE TABLE IF NOT EXISTS user_views (
    user_view_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id              UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    turn_id              UUID REFERENCES turns(turn_id) ON DELETE CASCADE,
    completeness         JSONB NOT NULL,
    user_state           JSONB,
    open_questions_queue JSONB,
    contradictions       JSONB,
    recent_corrections   JSONB,
    facts_snapshot       JSONB,
    hypotheses_snapshot  JSONB,
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_user_views_user ON user_views(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS session_theories (
    session_theory_id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id        UUID NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    turn_id           UUID REFERENCES turns(turn_id) ON DELETE CASCADE,
    theory            JSONB NOT NULL,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_session_theories_session
    ON session_theories(session_id, created_at DESC);

CREATE TABLE IF NOT EXISTS directives (
    directive_id      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id           UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    turn_id           UUID REFERENCES turns(turn_id) ON DELETE CASCADE,
    mode              TEXT NOT NULL,
    move              TEXT NOT NULL,
    scope             JSONB,
    voice_constraints JSONB,
    open_questions_to_carry JSONB,
    rationale         TEXT,
    confidence        REAL,
    fallback_reason   TEXT,
    created_at        TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_directives_user ON directives(user_id, created_at DESC);

CREATE TABLE IF NOT EXISTS re_examination_cards (
    card_id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id               UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    triggered_by_turn     UUID REFERENCES turns(turn_id) ON DELETE SET NULL,
    contradiction_summary TEXT,
    target_hypothesis_id  UUID,
    target_fact_key       TEXT,
    suggested_question    TEXT NOT NULL,
    consumed_by_turn      UUID REFERENCES turns(turn_id) ON DELETE SET NULL,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_cards_user_open
    ON re_examination_cards(user_id) WHERE consumed_by_turn IS NULL;

CREATE TABLE IF NOT EXISTS audit_findings (
    finding_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id            UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    audit_run_id       UUID NOT NULL,
    dimension          TEXT,
    priority           INT,
    suggested_question TEXT,
    consumed_by_turn   UUID REFERENCES turns(turn_id) ON DELETE SET NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_findings_user_open
    ON audit_findings(user_id) WHERE consumed_by_turn IS NULL;

CREATE TABLE IF NOT EXISTS checkpoints (
    checkpoint_id         UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id               UUID NOT NULL REFERENCES users(user_id) ON DELETE CASCADE,
    turn_id               UUID REFERENCES turns(turn_id) ON DELETE CASCADE,
    trigger               TEXT,
    user_model_snapshot   JSONB,
    user_response         TEXT,
    corrections_extracted JSONB,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_checkpoints_user ON checkpoints(user_id, created_at DESC);

ALTER TABLE turns ADD COLUMN IF NOT EXISTS directive_id UUID
    REFERENCES directives(directive_id) ON DELETE SET NULL;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS move_used TEXT;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS producer_used TEXT;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS turns_since_checkpoint INT;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS cognition_tokens_in INT DEFAULT 0;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS cognition_tokens_out INT DEFAULT 0;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS production_tokens_in INT DEFAULT 0;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS production_tokens_out INT DEFAULT 0;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS background_tokens_in INT DEFAULT 0;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS background_tokens_out INT DEFAULT 0;
ALTER TABLE turns ADD COLUMN IF NOT EXISTS total_cost_usd_estimate REAL DEFAULT 0;

ALTER TABLE sessions ADD COLUMN IF NOT EXISTS mode TEXT NOT NULL DEFAULT 'coach';
