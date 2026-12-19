"""Compare cross-encoder rerankers on the retained pipeline (header chunks, bge-m3, hybrid, top-10, 256 tokens).

  EMBEDDING_MODEL=BAAI/bge-m3 EMBEDDING_TAG=bge-m3 python -m benchmarks.reranker_compare
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import psycopg
from sentence_transformers import CrossEncoder

from benchmarks.retrieval_eval import load_questions, pct, rank_metrics
from rag import embedder
from settings import db_url
from rag.retriever import Retriever

RERANKERS = ["cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", "BAAI/bge-reranker-v2-m3"]
OUT = Path(__file__).resolve().parent / "reranker_compare.json"


def main(url=None):
    url = url or db_url("api")
    sys.stdout.reconfigure(encoding="utf-8")
    qs = load_questions()
    ans = [q for q in qs if q["gold"]]
    qv = dict(zip([q["id"] for q in qs], embedder.embed([q["question"] for q in qs], kind="query")))
    report = {}
    with psycopg.connect(url, autocommit=True) as conn:
        ret = Retriever(conn, strategy="header", rerank_top=10)
        cands = {q["id"]: ret.search(q["question"], "hybrid", k=10, qvec=qv[q["id"]]) for q in qs}
        for name in RERANKERS:
            ce = CrossEncoder(name, device="cpu", max_length=256)
            ce.predict([("warm up", "warm up")])
            ms, lat, top = [], [], {}
            for i, q in enumerate(qs, 1):
                hits = [h for h in cands[q["id"]]]
                t = time.perf_counter()
                scores = ce.predict([(q["question"], h.content) for h in hits])
                lat.append((time.perf_counter() - t) * 1000)
                ranked = [h for _, h in sorted(zip(scores, hits), key=lambda x: -x[0])]
                top[q["id"]] = float(max(scores))
                if q["gold"]:
                    ms.append(rank_metrics(ranked, q["gold"], "section"))
                if i % 10 == 0:
                    print(f"  {name.split('/')[-1]}: {i}/{len(qs)} questions", flush=True)
            res = {k: round(statistics.mean(m[k] for m in ms), 4) for k in ("recall@1", "recall@5", "mrr", "ndcg@10")}
            res.update(rerank_ms_p50=round(pct(lat, 50)), rerank_ms_p95=round(pct(lat, 95)),
                       top_score_answerable=[round(top[q["id"]], 4) for q in ans],
                       top_score_unanswerable={q["id"]: round(top[q["id"]], 4) for q in qs if not q["gold"]})
            report[name] = res
            print(name, {k: v for k, v in res.items() if not k.startswith("top_score")},
                  "| min answerable", min(res["top_score_answerable"]), "| unanswerable", res["top_score_unanswerable"], flush=True)
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("report ->", OUT.name)


if __name__ == "__main__":
    main()
