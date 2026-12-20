"""Step 3 completion: semantic chunking vs fixed vs structure-aware, same retrieval chain.

  python -m benchmarks.chunking_semantic_eval        (run from solution/, database up)

The documents are re-extracted and sanitised in memory exactly as the ingestion does, then cut
with ingestion.chunking.chunk_semantic (percentile breakpoint on bge-m3 neighbour similarity).
The semantic chunks and their embeddings are inserted INSIDE A TRANSACTION THAT IS ROLLED BACK:
the indexed corpus used by the API is never modified. Header and fixed chunks already in the
database are evaluated on the same connection with the same questions and metrics as
benchmarks/retrieval_eval.py (section level, 60 questions).

Three breakpoint percentiles are reported (10, 25, 50). They are NOT tuned on a separate set:
picking the best one would be optimistic, so all three are shown.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from benchmarks.retrieval_eval import load_questions, mean_dict, norm, pct, rank_metrics
from ingestion import ocr_merge, run_ingestion as RI
from ingestion.chunking import chunk_semantic
from rag import embedder
from rag.retriever import MODES, Retriever
from settings import db_url

SOL = Path(__file__).resolve().parents[1]
OUT = SOL / "benchmarks" / "chunking_semantic_report.json"
PERCENTILES = (10, 25, 50)


def evaluate(conn, strategy, questions, qvec, embed_ms):
    res = {}
    ans = [q for q in questions if q["gold"]]
    for mode in MODES:
        ret = Retriever(conn, strategy=strategy)
        ms, lat = [], []
        for q in ans:
            hits = ret.search(q["question"], mode=mode, k=10, qvec=qvec[q["id"]])
            lat.append(embed_ms * (mode != "sparse") + ret.timings["search_ms"] + ret.timings["rerank_ms"])
            ms.append(rank_metrics(hits, q["gold"], "section"))
        res[mode] = {**{k: v for k, v in mean_dict(ms).items() if k in ("recall@1", "recall@5", "mrr", "ndcg@10")},
                     "p95_ms": round(pct(lat, 95))}
    return res


def storage(conn, strategy):
    r = conn.execute("""
        SELECT count(*), round(avg(array_length(regexp_split_to_array(trim(c.content), '\\s+'), 1)), 1),
               round(avg(length(c.content)), 1), sum(pg_column_size(e.embedding)), sum(pg_column_size(c.tsv))
        FROM docs.chunks c LEFT JOIN docs.chunk_embeddings e ON e.chunk_id = c.chunk_id AND e.model = %s
        WHERE c.strategy = %s""", (embedder.EMBED_TAG, strategy)).fetchone()
    return {"n_chunks": r[0], "avg_words": float(r[1]), "avg_chars": float(r[2]),
            "vector_kb": round((r[3] or 0) / 1024), "tsvector_kb": round((r[4] or 0) / 1024)}


def gold_coverage(conn, strategy, questions):
    rows = conn.execute("""SELECT d.source_id, c.content FROM docs.chunks c JOIN docs.documents d USING (document_id)
                           WHERE c.strategy = %s""", (strategy,)).fetchall()
    items = [(src, ev) for q in questions for src, ev in q["gold"]]
    ok = sum(any(s == src and norm(ev) in norm(c) for s, c in rows) for src, ev in items)
    return {"evidence_in_one_chunk": ok, "evidence_total": len(items)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_questions()
    t0 = time.perf_counter()
    manifest = RI.load_manifest()
    by_sid = {d["source_id"]: d for d in manifest}
    extractions = RI.extract_all(manifest, ocr_merge.load(SOL / "data" / "ocr_outputs.json"), [])
    flags = {ex.source_id: RI.sanitize_blocks(ex, by_sid[ex.source_id]["title"]) for ex in extractions}
    print(f"{len(extractions)} documents re-extracted in {time.perf_counter() - t0:.1f} s")

    cache: dict[str, np.ndarray] = {}

    def embed_fn(texts):
        todo = [t for t in dict.fromkeys(texts) if t not in cache]
        if todo:
            for t, v in zip(todo, embedder.embed(todo, kind="passage")):
                cache[t] = v
        return np.stack([cache[t] for t in texts])

    qvecs = embedder.embed([q["question"] for q in questions], kind="query", batch_size=8)
    t1 = time.perf_counter()
    embedder.embed([q["question"] for q in questions[:16]], kind="query", batch_size=8)
    embed_ms = (time.perf_counter() - t1) * 1000 / 16
    qvec = {q["id"]: v for q, v in zip(questions, qvecs)}
    embedder.rerank_scores("warm up", ["warm up"])

    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "embedding_model": embedder.EMBED_MODEL,
              "reranker_model": embedder.RERANK_MODEL, "n_questions": len(questions),
              "n_answerable": sum(1 for q in questions if q["gold"]), "level": "section", "strategies": {}}

    with psycopg.connect(db_url("ingest")) as conn:            # NOT autocommit: everything is rolled back
        register_vector(conn)
        ids = dict(conn.execute("SELECT source_id, document_id FROM docs.documents").fetchall())
        for strat in ("header", "fixed"):
            report["strategies"][strat] = {**storage(conn, strat), **gold_coverage(conn, strat, questions),
                                           "results": evaluate(conn, strat, questions, qvec, embed_ms)}
            print(strat, report["strategies"][strat])
        for p in PERCENTILES:
            name = f"semantic_p{p}"
            ts = time.perf_counter()
            chunks = [c for ex in extractions
                      for c in chunk_semantic(ex, ex.locator_fn, flags[ex.source_id], embed_fn, p, name)]
            chunk_s = time.perf_counter() - ts
            vecs = embedder.embed([c.content for c in chunks], kind="passage")
            with conn.cursor() as cur:
                for c, v in zip(chunks, vecs):
                    cid = cur.execute(
                        """INSERT INTO docs.chunks (document_id, strategy, position, page, section_path, locator, content,
                               content_type, lang, n_tokens, injection_flag) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                           RETURNING chunk_id""",
                        (ids[c.source_id], c.strategy, c.position, c.page, c.section_path or None, c.locator, c.content,
                         c.content_type, by_sid[c.source_id]["language"], c.n_tokens, c.injection_flag)).fetchone()[0]
                    cur.execute("INSERT INTO docs.chunk_embeddings (chunk_id, model, embedding) VALUES (%s,%s,%s)",
                                (cid, embedder.EMBED_TAG, v.astype(np.float32)))
            report["strategies"][name] = {"breakpoint_percentile": p, "chunking_s": round(chunk_s, 1),
                                          **storage(conn, name), **gold_coverage(conn, name, questions),
                                          "results": evaluate(conn, name, questions, qvec, embed_ms)}
            print(name, report["strategies"][name])
        conn.rollback()                                          # the indexed corpus stays untouched
        left = conn.execute("SELECT count(*) FROM docs.chunks WHERE strategy LIKE 'semantic%'").fetchone()[0]
        report["semantic_chunks_left_in_db"] = left
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("report ->", OUT, "| semantic chunks left in DB:", left)


if __name__ == "__main__":
    main()
