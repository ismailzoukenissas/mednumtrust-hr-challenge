"""Embedding model and cross-encoder reranker (CPU), loaded once per process.

The SAME embedding model must embed the chunks (offline, rag/embed_chunks.py) and the questions
(online, API). It is recorded in docs.chunk_embeddings.model, so a mismatch is detectable.

Retained models (benchmarks/retrieval_report_*.json, benchmarks/reranker_compare.json):
  - BAAI/bge-m3 (1024 dims): section MRR 0.955 / recall@5 1.000 in dense mode, vs 0.886 / 0.946
    for intfloat/multilingual-e5-small (384 dims, needs "query: " / "passage: " prefixes).
  - cross-encoder/mmarco-mMiniLMv2-L12-H384-v1: rerank p95 0.53 s on CPU. BAAI/bge-reranker-v2-m3
    is slightly better (MRR +0.009) but its p95 is 11.8 s on CPU, above the 8 s end-to-end budget.
All of them can be swapped through environment variables.
"""
from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

EMBED_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-m3")
EMBED_TAG = os.getenv("EMBEDDING_TAG", "bge-m3")          # value stored in docs.chunk_embeddings.model
RERANK_MODEL = os.getenv("RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1")
MAX_SEQ = 512                                             # longest chunk ≈ 320 words
RERANK_MAX_SEQ = int(os.getenv("RERANK_MAX_SEQ", "256"))  # question + passage; 256 halves latency, same quality
_E5 = "e5" in EMBED_MODEL.lower()
PREFIX = {"query": "query: ", "passage": "passage: "} if _E5 else {"query": "", "passage": ""}


@lru_cache(maxsize=1)
def _embedder():
    from sentence_transformers import SentenceTransformer
    m = SentenceTransformer(EMBED_MODEL, device="cpu")
    m.max_seq_length = min(MAX_SEQ, m.max_seq_length or MAX_SEQ)
    return m


@lru_cache(maxsize=1)
def _reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(RERANK_MODEL, device="cpu", max_length=RERANK_MAX_SEQ)


def embed(texts: list[str], kind: str = "query", batch_size: int = 16) -> np.ndarray:
    """L2-normalised embeddings (cosine similarity = dot product). kind: 'query' or 'passage'."""
    p = PREFIX[kind]
    return _embedder().encode([p + t for t in texts], batch_size=batch_size, normalize_embeddings=True,
                              convert_to_numpy=True, show_progress_bar=False)


def rerank_scores(question: str, passages: list[str]) -> list[float]:
    """Cross-encoder relevance logit for each (question, passage) pair (higher = more relevant)."""
    if not passages:
        return []
    return [float(s) for s in _reranker().predict([(question, p) for p in passages], show_progress_bar=False)]


def dimension() -> int:
    return _embedder().get_sentence_embedding_dimension()
