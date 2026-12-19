"""NL2SQL retrieval benchmark (Datrics levels, table search, example ranking) - no LLM call.

  python -m benchmarks.nl2sql_retrieval_eval          (from solution/, database running)

Sets:
  dev   14 NL2SQL questions of eval/questions_dev.jsonl, gold tables taken from gold_sql
  loo   18 KB examples, each searched with its own example removed
  hold  benchmarks/nl2sql_holdout.jsonl, written before any measurement:
        T01-T20 new questions with hand-labelled tables, E37-E54 new wordings of each KB example
Measures: table recall / precision (with examples, and documentation only), example top-1 on the new
wordings, exact-match (L0) hits and false hits. Writes benchmarks/nl2sql_retrieval_report.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import psycopg
import sqlglot

from nl2sql.retrieve import KnowledgeBase
from rag import embedder
from settings import db_url

SOL = Path(__file__).resolve().parents[1]
ROOT = SOL.parent
CONFIGS = {
    "baseline (max over fields)": {"doc_search": "max"},
    "separate N/M/E, top 1": {"doc_search": "separate", "kind_top": 1, "kinds": ("name", "description", "entities")},
    "separate N/M/E, top 2": {"doc_search": "separate", "kind_top": 2, "kinds": ("name", "description", "entities")},
    "separate N/M/E/C, top 1": {"doc_search": "separate", "kind_top": 1,
                                "kinds": ("name", "description", "entities", "connected_tables")},
    "separate N/M/E/C + multi-query": {"doc_search": "separate", "kind_top": 1, "multi_query": True,
                                       "kinds": ("name", "description", "entities", "connected_tables")},
    "progressive examples (N, N+M, expanded)": {"ex_search": "progressive"},
}


def tables_of(sql: str, dialect: str) -> set[str]:
    t = sqlglot.parse_one(sql, read=dialect)
    return ({x.name.lower() for x in t.find_all(sqlglot.exp.Table)}
            - {c.alias_or_name.lower() for c in t.find_all(sqlglot.exp.CTE)} - {"whoami", "team_salary_stats"})


def prf(items):
    tp = sum(len(set(r) & g) for r, g in items)
    fp = sum(len(set(r) - g) for r, g in items)
    fn = sum(len(g - set(r)) for r, g in items)
    return {"recall": round(tp / (tp + fn), 3), "precision": round(tp / (tp + fp), 3),
            "full_recall_rate": round(sum(g <= set(r) for r, g in items) / len(items), 3)}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    conn = psycopg.connect(db_url("api"), autocommit=True)
    dev = [json.loads(l) for l in (ROOT / "eval" / "questions_dev.jsonl").read_text(encoding="utf-8").splitlines()]
    dev = [(q["question"], tables_of(q["gold_sql"], "sqlite"), None) for q in dev if q["category"] == "nl2sql"]
    kb0 = KnowledgeBase(conn)
    loo = [(e["question"], tables_of(e["sql"], "postgres"), {eid}) for eid, e in kb0.examples.items()]
    hold = [json.loads(l) for l in (SOL / "benchmarks" / "nl2sql_holdout.jsonl").read_text(encoding="utf-8").splitlines()]
    hold_t = [(h["question"], set(h["tables"]), None) for h in hold if "tables" in h]
    hold_e = [(h["question"], h["example"]) for h in hold if "example" in h]
    vec = {}
    for q in {x[0] for x in dev + loo + hold_t} | {x[0] for x in hold_e}:
        vec[q] = embedder.embed([q], kind="query")[0]

    report = {"tables": {}, "examples": {}, "exact_match": {}}
    for name, params in CONFIGS.items():
        kb = KnowledgeBase(conn, **params)
        row = {}
        for set_name, items, use_ex in (("dev", dev, True), ("dev_docs_only", dev, False), ("loo", loo, True),
                                        ("hold", hold_t, True), ("hold_docs_only", hold_t, False)):
            got = [(kb.retrieve(q, qvec=vec[q], role="hr_admin", exclude_examples=ex, use_examples=use_ex).tables, g)
                   for q, g, ex in items]
            row[set_name] = prf(got)
        report["tables"][name] = row
        print(f"{name:28s} " + "  ".join(f"{k}: R={v['recall']:.2f} P={v['precision']:.2f}" for k, v in row.items()))

    for name, params in (("cosine, max over vectors", {}), ("cosine + cross-encoder", {"ex_rerank": True}),
                         ("progressive N -> N+M -> expanded", {"ex_search": "progressive"}),
                         ("progressive + cross-encoder", {"ex_search": "progressive", "ex_rerank": True})):
        kb = KnowledgeBase(conn, **params)
        top1, levels, stages = 0, {}, {}
        misses = []
        for q, eid in hold_e:
            r = kb.retrieve(q, qvec=vec[q], role="hr_admin")
            ok = bool(r.candidates) and r.candidates[0][0] == eid
            top1 += ok
            levels[r.level] = levels.get(r.level, 0) + 1
            stages[r.stage] = stages.get(r.stage, 0) + 1
            if not ok:
                misses.append(f"E{eid} -> {r.candidates[0][0] if r.candidates else None}")
        # leave-one-out: the right example is removed, so the level should drop (no false "known question")
        loo_levels = {}
        for q, g, ex in loo:
            lv = kb.retrieve(q, qvec=vec[q], role="hr_admin", exclude_examples=ex).level
            loo_levels[lv] = loo_levels.get(lv, 0) + 1
        report["examples"][name] = {"top1": f"{top1}/{len(hold_e)}", "levels": levels, "stages": stages,
                                    "misses": misses, "loo_levels": loo_levels}
        print(f"examples {name:34s} top1 {top1}/{len(hold_e)} levels {levels} stages {stages} loo {loo_levels} misses {misses}")

    kb = KnowledgeBase(conn)
    stored = sum(kb.exact_match(e["question"], "hr_admin") is not None for e in kb.examples.values())
    new_wordings = [q for q, _ in hold_e if kb.exact_match(q, "hr_admin")]
    dev_hits = [q for q, _, _ in dev if kb.exact_match(q, "hr_admin")]
    variants = ["Combien de demandes de congés ont été refusées en 2024 ?", "Historique de salaire de MNT-0101",
                "Solde de RTT restant en 2025 pour le salarié MNT-0043", "Effectif au 1er janvier 2026"]
    false_hits = [q for q in variants if kb.exact_match(q, "hr_admin")]
    role_blocked = kb.exact_match("Historique de salaire de MNT-0100", "employee") is None
    report["exact_match"] = {"stored_questions_matched": f"{stored}/{len(kb.examples)}",
                             "new_wordings_matched": len(new_wordings), "dev_matched": len(dev_hits),
                             "parameter_variants_wrongly_matched": false_hits, "min_role_enforced": role_blocked,
                             "literal_forms": len(kb.exact)}
    print("exact match:", report["exact_match"])
    (SOL / "benchmarks" / "nl2sql_retrieval_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                                     encoding="utf-8")


if __name__ == "__main__":
    main()
