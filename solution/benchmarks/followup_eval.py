"""Paired FTS probe, using human reformulations. This isolates context, not LLM performance."""
import json
from pathlib import Path

import psycopg
from rag.retriever import Retriever
from settings import db_url

FRAGMENTS = {
    "R01": "Et pour mon mariage ?", "R04": "Et pour une nuit ?", "R06": "Et le plafond mensuel ?",
    "R08": "Et la formule Famille ?", "R10": "Et pour un cadre ?", "R12": "Et après combien de temps ?",
    "R35": "Et quel jour ?", "R37": "Quelle valeur maximale ?", "R38": "Et sa longueur minimale ?",
    "R44": "Dans quel délai ?", "R45": "Et les lunettes ?", "R46": "Pendant combien de temps ?",
}


def main():
    gold = {q["id"]: q for q in map(json.loads, Path(__file__).with_name("retrieval_questions.jsonl")
                                    .read_text(encoding="utf-8").splitlines())}
    with psycopg.connect(db_url(), autocommit=True) as conn:
        retriever = Retriever(conn)
        for mode in ("fragment", "human_rewrite"):
            ranks = []
            for qid, short in FRAGMENTS.items():
                row = gold[qid]
                docs = {g[0] for g in row["gold"]}
                hits = retriever.sparse(short if mode == "fragment" else row["question"])
                ranks.append(next((k for k, h in enumerate(hits[:5], 1) if h.source_id in docs), 0))
            print(mode, "n", len(ranks), "hit@1", ranks.count(1), "hit@5", sum(bool(r) for r in ranks),
                  "MRR@5", round(sum(1 / r for r in ranks if r) / len(ranks), 3))


if __name__ == "__main__":
    main()
