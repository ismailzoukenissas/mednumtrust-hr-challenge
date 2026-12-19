"""Retrieval benchmark: chunking strategy x retrieval mode.

  python -m benchmarks.retrieval_eval                (run from solution/, after rag.embed_chunks)
  python -m benchmarks.retrieval_eval --check-gold   (only validate the gold annotations)

Gold annotation (benchmarks/retrieval_questions.jsonl): list of [source_id, evidence substring].
  - document level : a hit is relevant if its source_id is a gold source_id
  - section level  : a hit is relevant if, in addition, its content contains the evidence string
                     (i.e. the passage that actually answers the question was retrieved)
Each gold item counts once (at its best rank) -> recall@k, MRR, nDCG@10 (binary gains).
Unanswerable questions (gold = []) are scored separately: the best reranker score is used to
calibrate an abstention threshold for the RAG step.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import psycopg

from rag import embedder
from settings import db_url
from rag.retriever import MODES, Retriever

SOL = Path(__file__).resolve().parents[1]
QFILE = SOL / "benchmarks" / "retrieval_questions.jsonl"
OUT = SOL / "benchmarks" / "retrieval_report.json"
STRATEGIES = ("header", "fixed")
KS = (1, 3, 5, 10)


def norm(s: str) -> str:
    return " ".join(s.replace("\u2019", "'").split()).lower()


def load_questions():
    return [json.loads(l) for l in QFILE.read_text(encoding="utf-8").splitlines() if l.strip()]


def check_gold(conn, questions) -> list[str]:
    errors = []
    for strat in STRATEGIES:
        rows = conn.execute("""SELECT d.source_id, c.content FROM docs.chunks c JOIN docs.documents d USING (document_id)
                               WHERE c.strategy = %s""", (strat,)).fetchall()
        for q in questions:
            for src, ev in q["gold"]:
                if not any(s == src and norm(ev) in norm(c) for s, c in rows):
                    errors.append(f"{q['id']} [{strat}] evidence not found: {src} :: {ev!r}")
    return errors


def rank_metrics(hits, gold, level: str) -> dict:
    """hits: list of Hit (ranked). gold: list of [src, evidence]."""
    if level == "doc":
        items = sorted({src for src, _ in gold})
        match = lambda h, it: h.source_id == it
    else:
        items = [tuple(g) for g in gold]
        match = lambda h, it: h.source_id == it[0] and norm(it[1]) in norm(h.content)
    first = {}
    for it in items:
        for r, h in enumerate(hits, 1):
            if match(h, it):
                first[it] = r
                break
    out = {f"recall@{k}": sum(1 for r in first.values() if r <= k) / len(items) for k in KS}
    out["mrr"] = 1.0 / min(first.values()) if first else 0.0
    dcg = sum(1.0 / math.log2(r + 1) for r in first.values() if r <= 10)
    idcg = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(items), 10) + 1))
    out["ndcg@10"] = dcg / idcg
    return out


def mean_dict(ds: list[dict]) -> dict:
    return {k: round(statistics.mean(d[k] for d in ds), 4) for k in ds[0]} if ds else {}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(math.ceil(p / 100 * len(xs))) - 1)] if xs else 0.0


def storage_stats(conn) -> dict:
    per = {r[0]: {"n_chunks": r[1], "avg_tokens": float(r[2]), "avg_chars": float(r[3]),
                  "vector_bytes": int(r[4] or 0), "tsvector_bytes": int(r[5] or 0)}
           for r in conn.execute("""
        SELECT c.strategy, count(*), round(avg(c.n_tokens), 1), round(avg(length(c.content)), 1),
               sum(pg_column_size(e.embedding)), sum(pg_column_size(c.tsv))
        FROM docs.chunks c LEFT JOIN docs.chunk_embeddings e ON e.chunk_id = c.chunk_id AND e.model = %s
        GROUP BY c.strategy""", (embedder.EMBED_TAG,)).fetchall()}
    idx = dict(conn.execute("""SELECT indexrelid::regclass::text, pg_relation_size(indexrelid)
                               FROM pg_index WHERE indrelid IN ('docs.chunk_embeddings'::regclass, 'docs.chunks'::regclass)
                            """).fetchall())
    return {"per_strategy": per, "index_bytes_all_strategies": idx}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=db_url("api"))
    ap.add_argument("--check-gold", action="store_true")
    ap.add_argument("--out", default=str(OUT), help="report path (one per model combination)")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    questions = load_questions()

    with psycopg.connect(a.url, autocommit=True) as conn:
        errs = check_gold(conn, questions)
        for e in errs:
            print("GOLD ERROR:", e)
        if a.check_gold or errs:
            print(f"{len(questions)} questions, {len(errs)} gold errors")
            sys.exit(1 if errs else 0)

        answerable = [q for q in questions if q["gold"]]
        unanswerable = [q for q in questions if not q["gold"]]
        t0 = time.perf_counter()
        qvecs = embedder.embed([q["question"] for q in questions], kind="query", batch_size=8)
        embed_ms = (time.perf_counter() - t0) * 1000 / len(questions)
        qvec = {q["id"]: v for q, v in zip(questions, qvecs)}
        embedder.rerank_scores("warm up", ["warm up"])

        results, per_question = {}, {}
        for strat in STRATEGIES:
            for mode in MODES:
                ret = Retriever(conn, strategy=strat)
                rows, lat = [], []
                for q in questions:
                    hits = ret.search(q["question"], mode=mode, k=10, qvec=qvec[q["id"]])
                    lat.append(embed_ms * (mode != "sparse") + ret.timings["search_ms"] + ret.timings["rerank_ms"])
                    rec = {"id": q["id"], "top": [(h.source_id, h.locator) for h in hits[:3]],
                           "top_score": hits[0].score if hits else None}
                    if q["gold"]:
                        rec["doc"] = rank_metrics(hits, q["gold"], "doc")
                        rec["section"] = rank_metrics(hits, q["gold"], "section")
                    rows.append((q, rec))
                name = f"{strat}/{mode}"
                ans = [(q, r) for q, r in rows if q["gold"]]
                res = {"doc": mean_dict([r["doc"] for _, r in ans]),
                       "section": mean_dict([r["section"] for _, r in ans]),
                       "latency_ms": {"p50": round(pct(lat, 50), 1), "p95": round(pct(lat, 95), 1)}}
                for lang in ("fr", "en"):
                    sub = [r["section"] for q, r in ans if q["lang"] == lang]
                    res[f"section_{lang}"] = {"n": len(sub), **{k: v for k, v in mean_dict(sub).items()
                                                                  if k in ("recall@5", "mrr")}}
                for tag in ("jury", "cross_lingual", "stale_trap", "ocr", "vlm", "multi_source"):
                    sub = [r["section"] for q, r in ans if tag in q["tags"]]
                    if sub:
                        res[f"tag_{tag}"] = {"n": len(sub), **{k: v for k, v in mean_dict(sub).items()
                                                                 if k in ("recall@5", "mrr")}}
                if mode == "hybrid_rerank":
                    res["top_score_answerable"] = [round(r["top_score"], 4) for _, r in ans]
                    res["top_score_unanswerable"] = [round(r["top_score"], 4) for q, r in rows if not q["gold"]]
                results[name] = res
                per_question[name] = [r for _, r in rows]
                d, s = res["doc"], res["section"]
                print(f"{name:22s} doc R@5={d['recall@5']:.3f} MRR={d['mrr']:.3f} | section R@1={s['recall@1']:.3f} "
                      f"R@5={s['recall@5']:.3f} MRR={s['mrr']:.3f} nDCG={s['ndcg@10']:.3f} | p95 {res['latency_ms']['p95']:.0f} ms")

        # versioning ablation: same best pipeline WITHOUT the status filter
        stale = {}
        traps = [q for q in answerable if "stale_trap" in q["tags"]]
        for filt in (True, False):
            ret = Retriever(conn, strategy="header", published_only=filt)
            n_stale = 0
            for q in traps:
                hits = ret.search(q["question"], mode="hybrid_rerank", k=5, qvec=qvec[q["id"]])
                n_stale += any(h.status != "published" for h in hits)
            stale["published_only" if filt else "no_filter"] = {"questions": len(traps),
                                                                 "stale_doc_in_top5_rate": round(n_stale / len(traps), 3)}
        print("stale-doc rate (header/hybrid_rerank, top5):", stale)

        # reranker cost/quality trade-off: depth of the reranked list x max sequence length
        tuning = []
        for maxlen in (512, 256):
            embedder._reranker().max_length = maxlen
            for top in (20, 10, 5):
                ret = Retriever(conn, strategy="header", rerank_top=top)
                ms, lat = [], []
                for q in answerable:
                    hits = ret.search(q["question"], mode="hybrid_rerank", k=10, qvec=qvec[q["id"]])
                    lat.append(embed_ms + ret.timings["search_ms"] + ret.timings["rerank_ms"])
                    ms.append(rank_metrics(hits, q["gold"], "section"))
                row = {"max_length": maxlen, "rerank_top": top, **{k: v for k, v in mean_dict(ms).items()
                       if k in ("recall@1", "recall@5", "mrr", "ndcg@10")},
                       "p50_ms": round(pct(lat, 50)), "p95_ms": round(pct(lat, 95))}
                tuning.append(row)
                print("rerank tuning", row)
        embedder._reranker().max_length = embedder.RERANK_MAX_SEQ

        report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "embedding_model": embedder.EMBED_MODEL,
                  "reranker_model": embedder.RERANK_MODEL, "n_questions": len(questions),
                  "n_answerable": len(answerable), "n_unanswerable": len(unanswerable),
                  "question_embed_ms_cpu": round(embed_ms, 1), "storage": storage_stats(conn),
                  "results": results, "stale_ablation": stale, "rerank_tuning": tuning,
                  "per_question": per_question}
        out = Path(a.out)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
        print("report ->", out)


if __name__ == "__main__":
    main()
