"""Document retrieval over docs.chunks: dense (pgvector), sparse (PostgreSQL full text),
hybrid (Reciprocal Rank Fusion) and cross-encoder reranking.

Versioning is enforced in SQL: by default only chunks of documents with status = 'published'
are searchable, so the archived remote-work page can never outrank the current policy.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from . import embedder

MODES = ("dense", "sparse", "hybrid", "hybrid_rerank")


@dataclass
class Hit:
    chunk_id: int
    source_id: str
    locator: str
    content: str
    status: str
    score: float = 0.0
    ranks: dict = field(default_factory=dict)          # rank in each list (dense / sparse / rerank)

    def as_retrieved(self) -> dict:                     # shape of the API "retrieved" field
        return {"source_id": self.source_id, "chunk_id": str(self.chunk_id), "score": round(self.score, 4),
                "locator": self.locator}


_SELECT = """c.chunk_id, d.source_id, c.locator, c.content, d.status"""
_FILTER = """c.strategy = %(strategy)s AND (NOT %(published_only)s OR d.status = 'published')"""


class Retriever:
    def __init__(self, conn: psycopg.Connection, strategy: str = "header", published_only: bool = True,
                 pool: int = 30, rerank_top: int = 10, rrf_k: int = 60):
        # rerank_top=10 + reranker max_length=256: best MRR and p95 < 1 s on CPU (see retrieval_report.json)
        register_vector(conn)
        conn.execute("SET hnsw.ef_search = 200")          # filtered HNSW search must not starve
        self.conn, self.strategy, self.published_only = conn, strategy, published_only
        self.pool, self.rerank_top, self.rrf_k = pool, rerank_top, rrf_k
        self.timings: dict[str, float] = {}

    def _params(self, **kw):
        return {"strategy": self.strategy, "published_only": self.published_only, "k": self.pool,
                "model": embedder.EMBED_TAG, **kw}

    # ------------------------------------------------------------------ dense
    def dense(self, qvec: np.ndarray) -> list[Hit]:
        # same expression as the per-model partial HNSW index: (embedding::vector(N)) with model = tag
        dim = int(len(qvec))
        rows = self.conn.execute(
            f"""SELECT {_SELECT}, 1 - ((e.embedding::vector({dim})) <=> %(q)s) AS score
                FROM docs.chunk_embeddings e
                JOIN docs.chunks c USING (chunk_id) JOIN docs.documents d USING (document_id)
                WHERE e.model = %(model)s AND {_FILTER}
                ORDER BY (e.embedding::vector({dim})) <=> %(q)s LIMIT %(k)s""", self._params(q=qvec)).fetchall()
        return [Hit(*r[:5], score=float(r[5]), ranks={"dense": i + 1}) for i, r in enumerate(rows)]

    # ------------------------------------------------------------------ sparse
    def sparse(self, question: str) -> list[Hit]:
        # OR of the question's lexemes (stop words removed, French stemming); each lexeme is quoted
        # so that e-mails, hyphens, numbers cannot break the tsquery syntax.
        rows = self.conn.execute(
            f"""WITH q AS (
                    SELECT to_tsquery('simple', string_agg(quote_literal(l), ' | ')) AS q
                    FROM unnest(tsvector_to_array(to_tsvector('french', %(text)s))) AS l)
                SELECT {_SELECT}, ts_rank_cd(c.tsv, q.q, 1) AS score
                FROM docs.chunks c JOIN docs.documents d USING (document_id), q
                WHERE q.q IS NOT NULL AND c.tsv @@ q.q AND {_FILTER}
                ORDER BY score DESC LIMIT %(k)s""", self._params(text=question)).fetchall()
        return [Hit(*r[:5], score=float(r[5]), ranks={"sparse": i + 1}) for i, r in enumerate(rows)]

    # ------------------------------------------------------------------ hybrid (RRF)
    def hybrid(self, question: str, qvec: np.ndarray) -> list[Hit]:
        merged: dict[int, Hit] = {}
        for hits in (self.dense(qvec), self.sparse(question)):
            for h in hits:
                m = merged.setdefault(h.chunk_id, Hit(h.chunk_id, h.source_id, h.locator, h.content, h.status))
                m.ranks.update(h.ranks)
        for h in merged.values():
            h.score = sum(1.0 / (self.rrf_k + r) for r in h.ranks.values())
        return sorted(merged.values(), key=lambda h: h.score, reverse=True)

    # ------------------------------------------------------------------ rerank
    def rerank(self, question: str, hits: list[Hit]) -> list[Hit]:
        head = hits[: self.rerank_top]
        scores = embedder.rerank_scores(question, [h.content for h in head])
        for h, s in zip(head, scores):
            h.score = s
        ranked = sorted(head, key=lambda h: h.score, reverse=True)
        for i, h in enumerate(ranked):
            h.ranks["rerank"] = i + 1
        return ranked

    # ------------------------------------------------------------------ entry point
    def search(self, question: str, mode: str = "hybrid_rerank", k: int = 10,
               qvec: np.ndarray | None = None) -> list[Hit]:
        t0 = time.perf_counter()
        if mode != "sparse" and qvec is None:
            qvec = embedder.embed([question], kind="query")[0]
        t1 = time.perf_counter()
        if mode == "dense":
            hits = self.dense(qvec)
        elif mode == "sparse":
            hits = self.sparse(question)
        else:
            hits = self.hybrid(question, qvec)
        t2 = time.perf_counter()
        if mode == "hybrid_rerank":
            hits = self.rerank(question, hits)
        t3 = time.perf_counter()
        self.timings = {"embed_ms": (t1 - t0) * 1000, "search_ms": (t2 - t1) * 1000, "rerank_ms": (t3 - t2) * 1000}
        return hits[:k]
