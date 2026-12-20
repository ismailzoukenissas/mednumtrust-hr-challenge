"""Initialise the solution in one command — idempotent, run by the `init` service of docker compose.

  python -m bootstrap            run only the missing steps
  python -m bootstrap --force    rebuild documents, embeddings and knowledge base

Steps (each skipped when its output is already in the database):
  1. wait for PostgreSQL, then apply the schema migrations: db/init/NN_*.sql with NN >= 04. PostgreSQL
     only runs db/init on an EMPTY volume, so an existing installation would otherwise never receive a
     table added later (kb.proposals). Each file is idempotent and recorded in public.schema_migrations.
  2. ingestion            documents → docs.documents / docs.chunks        (ingestion.run_ingestion)
  3. chunk embeddings     docs.chunk_embeddings                           (rag.embed_chunks; vectors cached
                                                                           in data/embeddings_*.npz)
  4. NL2SQL knowledge base kb.table_docs / kb.examples / embeddings     (nl2sql.kb_build; LLM answers cached
                                                                           in data/kb_llm_cache.json, so no API quota)
  5. HRIS data quality   dq.data_quality_issues / dq.check_results        (data_quality; read-only on the HRIS,
                                                                           re-run on every start: a few seconds)
The knowledge base is never rebuilt when it exists without --force: it holds what users taught
through feedback (kb.glossary / kb.business_rules with origin 'feedback').
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time

import psycopg

from settings import db_url

SOL = __import__("pathlib").Path(__file__).resolve().parent
FIRST_MIGRATION = 4          # 00-03 create the initial schema and load the seed data (fresh volume only)


def wait_for_db(timeout_s: int = 120) -> None:
    t0 = time.time()
    while True:
        try:
            with psycopg.connect(db_url("admin"), connect_timeout=3) as c:
                c.execute("SELECT 1")
            return
        except psycopg.OperationalError:
            if time.time() - t0 > timeout_s:
                raise
            time.sleep(2)


def count(sql: str, *args) -> int:
    with psycopg.connect(db_url("admin")) as c:
        return c.execute(sql, args).fetchone()[0]


def migrate() -> list[str]:
    """Applies the db/init files numbered >= FIRST_MIGRATION that are not recorded yet."""
    applied = []
    with psycopg.connect(db_url("admin"), autocommit=True) as c:
        c.execute("""CREATE TABLE IF NOT EXISTS public.schema_migrations (
                         filename TEXT PRIMARY KEY, applied_at TIMESTAMPTZ NOT NULL DEFAULT now())""")
        done = {r[0] for r in c.execute("SELECT filename FROM public.schema_migrations")}
        for f in sorted((SOL / "db" / "init").glob("*.sql")):
            m = re.match(r"(\d+)_", f.name)
            if not m or int(m.group(1)) < FIRST_MIGRATION or f.name in done:
                continue
            with c.transaction():
                c.execute(f.read_text(encoding="utf-8"))
                c.execute("INSERT INTO public.schema_migrations (filename) VALUES (%s)", (f.name,))
            applied.append(f.name)
    print(f"[bootstrap] migrations: {', '.join(applied) if applied else 'up to date'}", flush=True)
    return applied


def step(name: str, module: str) -> None:
    print(f"[bootstrap] {name} …", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, "-m", module], check=True)
    print(f"[bootstrap] {name} done in {time.time() - t0:.0f} s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    wait_for_db()
    migrate()
    from rag.embedder import EMBED_TAG

    if a.force or count("SELECT count(*) FROM docs.chunks") == 0:
        step("ingestion", "ingestion.run_ingestion")
    else:
        print("[bootstrap] documents already ingested — skipped")
    missing = count("""SELECT count(*) FROM docs.chunks c WHERE NOT EXISTS
                       (SELECT 1 FROM docs.chunk_embeddings e WHERE e.chunk_id = c.chunk_id AND e.model = %s)""", EMBED_TAG)
    if a.force or missing:
        step(f"chunk embeddings ({missing} missing)", "rag.embed_chunks")
    else:
        print("[bootstrap] chunk embeddings complete — skipped")
    if a.force or count("SELECT count(*) FROM kb.examples") == 0 or count("SELECT count(*) FROM kb.table_docs") == 0:
        step("NL2SQL knowledge base", "nl2sql.kb_build")
    else:
        print("[bootstrap] knowledge base present — skipped")
    step("HRIS data quality", "data_quality")
    print("[bootstrap] ready", flush=True)


if __name__ == "__main__":
    main()
