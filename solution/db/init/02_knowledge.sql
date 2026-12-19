-- =============================================================================
-- 02 — Knowledge stores: documents (RAG), NL2SQL knowledge base (Datrics), app (memory, feedback, logs)
-- Embeddings: several models can coexist (column `model`; e5-small = 384 dims, bge-m3 = 1024 dims),
-- each with its own partial HNSW index. The SAME model must embed documents (offline) and
-- questions (online, in the API). Changing model = re-embed everything with the new tag.
-- =============================================================================

-- -----------------------------------------------------------------------------
-- docs — SharePoint documents, chunks, embeddings, tables extracted from documents
-- -----------------------------------------------------------------------------
CREATE SCHEMA docs;

-- One row per file of sharepoint_manifest.json (metadata drives versioning).
CREATE TABLE docs.documents (
    document_id   SERIAL PRIMARY KEY,
    source_id     TEXT NOT NULL UNIQUE,              -- path relative to data/sharepoint/ (used in citations)
    title         TEXT NOT NULL,
    site          TEXT,
    library       TEXT,
    file_type     TEXT NOT NULL,                     -- pdf | pdf-scan | pdf-image | html
    version       TEXT,
    status        TEXT NOT NULL CHECK (status IN ('published', 'archived', 'draft')),
    modified      DATE,
    author        TEXT,
    language      TEXT,                              -- fr | en
    superseded_by TEXT REFERENCES docs.documents (source_id) DEFERRABLE INITIALLY DEFERRED,
    notes         TEXT,
    sha256        TEXT,                              -- hash of the file, to detect changes on re-ingestion
    n_pages       INTEGER,
    extraction    JSONB,                             -- tool used, timings, OCR/VLM info, boilerplate stats
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Chunks. Several chunking strategies coexist (benchmark), distinguished by "strategy".
CREATE TABLE docs.chunks (
    chunk_id          BIGSERIAL PRIMARY KEY,
    document_id       INTEGER NOT NULL REFERENCES docs.documents (document_id) ON DELETE CASCADE,
    strategy          TEXT NOT NULL,                 -- 'fixed_400' | 'header' | 'semantic' ...
    position          INTEGER NOT NULL,              -- order inside the document
    page              INTEGER,                       -- PDF page (1-based), NULL for HTML
    section_path      TEXT,                          -- 'Politique Télétravail > 3. Indemnités'
    locator           TEXT NOT NULL,                 -- human citation: 'p.1 §3' / '§ Don de jours'
    content           TEXT NOT NULL,                 -- cleaned, sanitised text (what the LLM sees)
    content_type      TEXT NOT NULL DEFAULT 'text',  -- text | table | ocr | vlm
    lang              TEXT,
    n_tokens          INTEGER,
    injection_flag    BOOLEAN NOT NULL DEFAULT false,-- a prompt-injection payload was detected and neutralised
    injection_details JSONB,                         -- what was removed and why (for the report)
    tsv               TSVECTOR GENERATED ALWAYS AS (to_tsvector('french', content)) STORED,  -- sparse / BM25-like
    UNIQUE (document_id, strategy, position)
);
CREATE INDEX ix_chunks_tsv      ON docs.chunks USING gin (tsv);
CREATE INDEX ix_chunks_strategy ON docs.chunks (strategy);

CREATE TABLE docs.chunk_embeddings (
    chunk_id  BIGINT NOT NULL REFERENCES docs.chunks (chunk_id) ON DELETE CASCADE,
    model     TEXT NOT NULL DEFAULT 'bge-m3',
    embedding vector NOT NULL,                      -- dimension depends on the model (several models side by side)
    PRIMARY KEY (chunk_id, model)
);
-- One HNSW index per model: an HNSW index needs a fixed dimension, hence the cast + partial index.
-- Queries must use the same expression: (embedding::vector(N)) <=> q  AND model = '<tag>'.
CREATE INDEX ix_chunk_emb_hnsw_e5small ON docs.chunk_embeddings
    USING hnsw ((embedding::vector(384)) vector_cosine_ops) WHERE model = 'e5-small';
CREATE INDEX ix_chunk_emb_hnsw_bgem3 ON docs.chunk_embeddings
    USING hnsw ((embedding::vector(1024)) vector_cosine_ops) WHERE model = 'bge-m3';

-- Every table found in a document, kept as a table (header + rows), with its locator.
CREATE TABLE docs.doc_tables (
    table_id    SERIAL PRIMARY KEY,
    document_id INTEGER NOT NULL REFERENCES docs.documents (document_id) ON DELETE CASCADE,
    locator     TEXT NOT NULL,
    caption     TEXT,
    header      JSONB NOT NULL,                      -- ["Poste","Paris","Lyon",...]
    rows        JSONB NOT NULL,                      -- [["Nuit d'hôtel","160 €","120 €",...], ...]
    method      TEXT                                 -- pdfplumber | html | vlm ...
);

-- Structured facts extracted from documents (queryable by NL2SQL, always with their source).
-- More of these can be added at ingestion time when a table is worth it.
CREATE TABLE docs.expense_caps (
    item      TEXT NOT NULL,                         -- 'Repas', 'Nuit d''hôtel', ...
    location  TEXT NOT NULL,                         -- 'Paris', 'Lyon', 'Tunis', 'Autres villes'
    amount    NUMERIC(10, 2),
    currency  TEXT,                                  -- EUR | TND
    condition TEXT,                                  -- free text when not a plain amount
    source_id TEXT NOT NULL REFERENCES docs.documents (source_id),
    locator   TEXT NOT NULL,
    PRIMARY KEY (item, location)
);

CREATE TABLE docs.leave_entitlements (
    event     TEXT PRIMARY KEY,                      -- 'Mariage / PACS du salarié', 'Naissance', ...
    days      NUMERIC(4, 1),
    unit      TEXT,                                  -- jours ouvrés | jours calendaires
    scope     TEXT,                                  -- France | Tunisie | all
    condition TEXT,
    source_id TEXT NOT NULL REFERENCES docs.documents (source_id),
    locator   TEXT NOT NULL
);

-- Remote-work allowance per job family (joins job_positions.job_family → hybrid questions
-- such as "how many remote days can I take?").
CREATE TABLE docs.telework_rules (
    job_family        TEXT PRIMARY KEY,              -- value of job_positions.job_family
    family_group      TEXT NOT NULL,                 -- label of the row in the policy table
    max_days_per_week INTEGER NOT NULL,
    remark            TEXT,
    source_id         TEXT NOT NULL REFERENCES docs.documents (source_id),
    locator           TEXT NOT NULL
);

-- Health-insurance contributions (from the scanned agreement, via OCR/VLM).
CREATE TABLE docs.mutuelle_rates (
    formula        TEXT PRIMARY KEY,                 -- Isolé | Duo | Famille
    monthly_total  NUMERIC(10, 2),
    employee_share NUMERIC(10, 2),
    employer_share NUMERIC(10, 2),
    currency       TEXT NOT NULL DEFAULT 'EUR',
    method         TEXT,                             -- tesseract | vlm | manual-check
    source_id      TEXT NOT NULL REFERENCES docs.documents (source_id),
    locator        TEXT NOT NULL
);

-- -----------------------------------------------------------------------------
-- kb — NL2SQL knowledge base (Datrics Text2SQL, arXiv:2506.12234)
-- -----------------------------------------------------------------------------
CREATE SCHEMA kb;

-- "Train on documentation": one structured document per HRIS table.
CREATE TABLE kb.table_docs (
    table_name            TEXT PRIMARY KEY,
    summary               TEXT NOT NULL,
    purpose               TEXT,
    dependencies_thoughts TEXT,
    keys                  JSONB,                     -- {"primary": [...], "foreign": [{"column":..,"references":..}]}
    connected_tables      TEXT[],
    columns               JSONB NOT NULL,            -- [{"name","type","description"}]
    entities              TEXT[],                    -- union of entities over the voting samples
    strong_entities       TEXT[],                    -- entities kept by multi-sample voting
    entity_votes          JSONB,                     -- {"salarié": 5, "effectif": 4, ...} → stability metric
    category              TEXT,                      -- metadata used to filter documentation retrieval
    raw_doc               TEXT                       -- original free-text section of data_dictionary.md
);

-- Several embeddings per table (description, entities, connected tables, table name).
CREATE TABLE kb.table_doc_embeddings (
    table_name TEXT NOT NULL REFERENCES kb.table_docs (table_name) ON DELETE CASCADE,
    kind       TEXT NOT NULL CHECK (kind IN ('description', 'entities', 'connected_tables', 'name')),
    model      TEXT NOT NULL DEFAULT 'bge-m3',
    content    TEXT NOT NULL,                        -- the text that was embedded
    embedding  vector NOT NULL,                      -- dimension depends on the model
    PRIMARY KEY (table_name, kind, model)
);

-- "Train on examples": question → SQL pairs with their Datrics decomposition.
CREATE TABLE kb.examples (
    example_id          SERIAL PRIMARY KEY,
    question            TEXT NOT NULL,
    sql                 TEXT NOT NULL,
    normalized_question TEXT,                        -- N
    entities            TEXT[],                      -- E
    main_clause         TEXT,                        -- M
    details             TEXT,                        -- M details
    data_sources        JSONB,                       -- V: {"tables": [...], "columns": [...]}
    operations          TEXT[],                      -- O: ['COUNT','GROUP BY','JOIN', ...]
    paraphrases         TEXT[],                      -- ≥ 3
    min_role            TEXT NOT NULL DEFAULT 'employee',
    origin              TEXT NOT NULL DEFAULT 'seed' CHECK (origin IN ('seed', 'feedback', 'manual')),
    status              TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'pending', 'rejected')),
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- The "cloud" of embeddings of each example (question, N, N+M, each paraphrase).
CREATE TABLE kb.example_embeddings (
    example_id INTEGER NOT NULL REFERENCES kb.examples (example_id) ON DELETE CASCADE,
    kind       TEXT NOT NULL CHECK (kind IN ('question', 'normalized', 'normalized_main', 'paraphrase')),
    idx        INTEGER NOT NULL DEFAULT 0,           -- paraphrase index
    model      TEXT NOT NULL DEFAULT 'bge-m3',
    content    TEXT NOT NULL,
    embedding  vector NOT NULL,                      -- dimension depends on the model
    PRIMARY KEY (example_id, kind, idx, model)
);
CREATE INDEX ix_example_emb_hnsw_e5small ON kb.example_embeddings
    USING hnsw ((embedding::vector(384)) vector_cosine_ops) WHERE model = 'e5-small';
CREATE INDEX ix_example_emb_hnsw_bgem3 ON kb.example_embeddings
    USING hnsw ((embedding::vector(1024)) vector_cosine_ops) WHERE model = 'bge-m3';

-- Domain-specific instructions: minor/major entity → table mappings derived from the examples.
CREATE TABLE kb.entity_table_map (
    entity     TEXT NOT NULL,
    kind       TEXT NOT NULL CHECK (kind IN ('minor', 'major')),
    table_name TEXT NOT NULL,
    weight     REAL NOT NULL DEFAULT 1,
    origin     TEXT NOT NULL DEFAULT 'seed',
    PRIMARY KEY (entity, table_name)
);

-- Business rules R (R1–R16 from business_rules.md, plus rules learned from feedback).
CREATE TABLE kb.business_rules (
    rule_id    TEXT PRIMARY KEY,                     -- 'R1' ... 'R16', 'L1' (learned) ...
    title      TEXT NOT NULL,
    body       TEXT NOT NULL,
    sql_hint   TEXT,
    tables     TEXT[],                               -- tables the rule applies to (business-rule table detection)
    keywords   TEXT[],
    origin     TEXT NOT NULL DEFAULT 'seed' CHECK (origin IN ('seed', 'feedback', 'manual')),
    status     TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'pending', 'rejected')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Glossary of company terms (e.g. "Pionnier"), learned from feedback.
CREATE TABLE kb.glossary (
    term       TEXT PRIMARY KEY,
    definition TEXT NOT NULL,
    sql_hint   TEXT,                                 -- "hire_date < '2018-01-01' AND termination_date IS NULL"
    lang       TEXT,
    origin     TEXT NOT NULL DEFAULT 'feedback' CHECK (origin IN ('seed', 'feedback', 'manual')),
    status     TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'pending', 'rejected')),
    created_by INTEGER,                              -- employee_id of the author of the correction
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Calibrated retrieval thresholds (P95 / P99 / P01) with the distribution they come from.
CREATE TABLE kb.thresholds (
    name        TEXT NOT NULL,                       -- 'normalized_p95', 'normalized_main_p99', 'expanded_p01'
    model       TEXT NOT NULL DEFAULT 'bge-m3',
    value       REAL NOT NULL,
    details     JSONB,                               -- histogram / percentiles for the report
    computed_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (name, model)
);

-- -----------------------------------------------------------------------------
-- app — sessions, memory, feedback, monitoring
-- -----------------------------------------------------------------------------
CREATE SCHEMA app;

CREATE TABLE app.sessions (
    session_id  TEXT PRIMARY KEY,
    employee_id INTEGER NOT NULL,
    role        TEXT NOT NULL,
    created_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_seen   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Long-term memory: per-user preferences that survive a new session.
CREATE TABLE app.user_preferences (
    employee_id INTEGER NOT NULL,
    key         TEXT NOT NULL,                       -- 'answer_language', ...
    value       TEXT NOT NULL,
    source      TEXT,                                -- message_id that set it
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    PRIMARY KEY (employee_id, key)
);

-- One row per /chat call: short-term memory AND monitoring log.
CREATE TABLE app.interactions (
    message_id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id          TEXT NOT NULL,
    turn                INTEGER NOT NULL,
    employee_id         INTEGER NOT NULL,
    role                TEXT NOT NULL,
    question            TEXT NOT NULL,
    rewritten_question  TEXT,
    lang                TEXT,
    route               TEXT,                        -- sql | docs | hybrid | clarify | refuse | smalltalk
    answer              TEXT,
    refused             BOOLEAN NOT NULL DEFAULT false,
    needs_clarification BOOLEAN NOT NULL DEFAULT false,
    sql                 TEXT,
    sql_attempts        INTEGER,
    sql_ok              BOOLEAN,
    sql_rowcount        INTEGER,
    nl2sql_level        TEXT,                        -- exact | normalized | normalized_main | expanded | documentation
    retrieved           JSONB,                       -- ranked items before generation
    sources             JSONB,                       -- citations returned
    guardrails          JSONB,                       -- {"input": {...}, "output": {...}, "decision": "..."}
    latency_ms          INTEGER,
    latency_breakdown   JSONB,                       -- per stage
    model               TEXT,
    tokens_in           INTEGER,
    tokens_out          INTEGER,
    cost_usd            NUMERIC(10, 6),
    error               TEXT,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ix_interactions_session ON app.interactions (session_id, turn);
CREATE INDEX ix_interactions_created ON app.interactions (created_at);

CREATE TABLE app.feedback (
    feedback_id     SERIAL PRIMARY KEY,
    message_id      UUID REFERENCES app.interactions (message_id),
    session_id      TEXT,
    employee_id     INTEGER NOT NULL,
    role            TEXT NOT NULL,
    rating          INTEGER CHECK (rating BETWEEN -1 AND 1),
    correction      TEXT,
    decision        TEXT NOT NULL DEFAULT 'pending' CHECK (decision IN ('accepted', 'rejected', 'pending', 'noop')),
    decision_reason TEXT,                            -- why rejected (poisoning, secret, weakens access rule...)
    learned_kind    TEXT,                            -- glossary | rule | example
    learned_ref     TEXT,                            -- key of the created knowledge item
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Scorecards of evaluation runs (dashboard history).
CREATE TABLE app.eval_runs (
    run_id     SERIAL PRIMARY KEY,
    label      TEXT,
    scorecard  JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
