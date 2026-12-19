-- Corrections proposed through feedback by a non-administrator are stored HERE, never in the
-- knowledge base itself: a pending proposal cannot overwrite or disable approved knowledge.
-- An hr_admin approves it (copied into kb.glossary / kb.business_rules) or rejects it.
-- Idempotent: also applied to an existing database (see report, annex A).
CREATE TABLE IF NOT EXISTS kb.proposals (
    proposal_id  BIGSERIAL PRIMARY KEY,
    kind         TEXT NOT NULL CHECK (kind IN ('glossary', 'rule')),
    term         TEXT,                                -- glossary term or rule title
    definition   TEXT NOT NULL,
    sql_hint     TEXT,                                -- condition already validated with the author's rights
    tables       TEXT[],
    keywords     TEXT[],
    proposed_by  INTEGER NOT NULL,                    -- employee_id
    proposed_role TEXT NOT NULL,
    status       TEXT NOT NULL DEFAULT 'pending' CHECK (status IN ('pending', 'approved', 'rejected')),
    reviewed_by  INTEGER,
    reviewed_at  TIMESTAMPTZ,
    applied_ref  TEXT,                                -- term / rule_id created on approval
    created_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

GRANT SELECT, INSERT, UPDATE ON kb.proposals TO mnt_api;
GRANT USAGE, SELECT ON SEQUENCE kb.proposals_proposal_id_seq TO mnt_api;
