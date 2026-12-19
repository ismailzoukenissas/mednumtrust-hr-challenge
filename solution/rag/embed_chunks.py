"""Embed every chunk of docs.chunks and store the vectors in docs.chunk_embeddings.

  python -m rag.embed_chunks                    (connection: settings.db_url('ingest'))
  (run from solution/)

Vectors are cached in data/embeddings_<tag>.npz keyed by sha256(content), so re-running the
ingestion (which recreates the chunks) does not recompute unchanged chunks.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from . import embedder
from settings import db_url

SOL = Path(__file__).resolve().parents[1]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=db_url("ingest"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cache_path = SOL / "data" / f"embeddings_{embedder.EMBED_TAG}.npz"
    cache = dict(np.load(cache_path)) if cache_path.exists() else {}

    with psycopg.connect(a.url) as conn:
        register_vector(conn)
        rows = conn.execute("SELECT chunk_id, content FROM docs.chunks ORDER BY chunk_id").fetchall()
        keys = [sha(c) for _, c in rows]
        todo = [(i, c) for i, ((_, c), k) in enumerate(zip(rows, keys)) if k not in cache]
        t0 = time.perf_counter()
        if todo:
            vecs = embedder.embed([c for _, c in todo], kind="passage")
            for (i, _), v in zip(todo, vecs):
                cache[keys[i]] = v.astype(np.float32)
        secs = time.perf_counter() - t0
        with conn.transaction():
            conn.execute("DELETE FROM docs.chunk_embeddings WHERE model = %s", (embedder.EMBED_TAG,))
            with conn.cursor().copy("COPY docs.chunk_embeddings (chunk_id, model, embedding) FROM STDIN WITH (FORMAT BINARY)") as cp:
                cp.set_types(["bigint", "text", "vector"])
                for (cid, _), k in zip(rows, keys):
                    cp.write_row((cid, embedder.EMBED_TAG, cache[k]))
    np.savez_compressed(cache_path, **cache)
    print(f"{len(rows)} chunks, {len(todo)} newly embedded in {secs:.1f} s "
          f"({secs / max(1, len(todo)):.3f} s/chunk), model={embedder.EMBED_MODEL}, dim={len(next(iter(cache.values())))}")


if __name__ == "__main__":
    main()
