-- =============================================================================
-- 00 — Extensions
-- Executed automatically by the postgres image on first start (psql, ON_ERROR_STOP=1).
-- =============================================================================
CREATE EXTENSION IF NOT EXISTS vector;     -- pgvector: embeddings column type + <=> operators
CREATE EXTENSION IF NOT EXISTS pg_trgm;    -- trigram similarity (fuzzy entity / name matching)
