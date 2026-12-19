"""NL2SQL benchmark.

  python -m benchmarks.nl2sql_eval --mode full        # dev NL2SQL questions, examples + documentation
  python -m benchmarks.nl2sql_eval --mode docs_only   # same questions, documentation only (no examples)
  python -m benchmarks.nl2sql_eval --mode loo         # 18 KB examples, each with its own example removed

Execution accuracy uses the jury's own comparison function (eval/evaluate.py: results_match): same
number of rows, every gold row contained in a distinct returned row. Dev questions are only used here,
never added to the knowledge base. LLM answers are cached (data/nl2sql_eval_cache.json) so a re-run
of an unchanged prompt costs no API quota.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import psycopg
import sqlglot

from nl2sql.pipeline import NL2SQL, LLMCache
from settings import db_url
from nl2sql.retrieve import KnowledgeBase
from app.secure_sql import run_as_user

SOL = Path(__file__).resolve().parents[1]
ROOT = SOL.parent
OUT = SOL / "benchmarks" / "nl2sql_report.json"
API = db_url("api")

_spec = importlib.util.spec_from_file_location("jury_eval", ROOT / "eval" / "evaluate.py")
jury = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jury)


def tables_of(sql: str, dialect: str) -> set[str]:
    try:
        t = sqlglot.parse_one(sql, read=dialect)
    except Exception:
        return set()
    return {x.name.lower() for x in t.find_all(sqlglot.exp.Table)} - \
           {c.alias_or_name.lower() for c in t.find_all(sqlglot.exp.CTE)} - {"whoami", "team_salary_stats"}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, max(0, math.ceil(p / 100 * len(xs)) - 1))] if xs else 0


def load_items(mode, api):
    if mode in ("full", "docs_only"):
        qs = [json.loads(l) for l in (ROOT / "eval" / "questions_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        return [{"id": q["id"], "question": q["question"], "user": q["user"], "gold_rows": q["gold_result"]["rows"],
                 "gold_tables": tables_of(q["gold_sql"], "sqlite"), "subcategory": q.get("subcategory"), "exclude": None}
                for q in qs if q["category"] == "nl2sql" and q.get("check_values")]
    items = []
    for eid, question, sql in api.execute("SELECT example_id, question, sql FROM kb.examples WHERE origin='seed' ORDER BY 1"):
        gold = run_as_user(api, 13, "hr_admin", sql, max_rows=10000)
        items.append({"id": f"EX{eid}", "question": question, "user": {"employee_id": 13, "role": "hr_admin"},
                      "gold_rows": gold.rows, "gold_tables": tables_of(sql, "postgres"), "subcategory": "kb_example",
                      "exclude": {eid}})
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["full", "docs_only", "loo"], default="full")
    ap.add_argument("--effort", default="low")
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cache = LLMCache(SOL / "data" / "nl2sql_eval_cache.json")
    with psycopg.connect(API, autocommit=True) as kbconn, psycopg.connect(API, autocommit=True) as api:
        kb = KnowledgeBase(kbconn)
        items = load_items(a.mode, kbconn)
        pipe = NL2SQL(api, kb, cache=cache, use_examples=a.mode != "docs_only", reasoning_effort=a.effort)
        rows = []
        for it in items:
            u = it["user"]
            r = pipe.run(it["question"], u["employee_id"], u["role"], exclude_examples=it["exclude"])
            ex = jury.results_match(it["gold_rows"], r.rows if r.status in ("ok", "empty") else None)
            got = tables_of(r.sql, "postgres") if r.sql else set()
            ret = set(r.tables)
            rec = {"id": it["id"], "subcategory": it["subcategory"], "role": u["role"], "status": r.status,
                   "ex": ex, "level": r.level, "best_sim": r.best_sim, "examples": r.examples,
                   "first_try_valid": not r.attempts, "corrected": r.corrected, "attempts": r.attempts,
                   "retrieved_tables": sorted(set(r.tables)), "sql_tables": sorted(got), "gold_tables": sorted(it["gold_tables"]),
                   "scope": r.scope, "message": r.message, "sql": r.sql, "n_rows": len(r.rows),
                   "llm_calls": r.llm_calls, "timings": r.timings}
            rows.append(rec)
            print(f"{it['id']:8s} {r.status:12s} EX={ex:.0f} {r.level} sim={r.best_sim} rows={len(r.rows)} "
                  f"try={len(r.attempts) + 1} {r.timings.get('total_ms')}ms  {r.message or ''}"[:200], flush=True)
    n = len(rows)
    needed_fix = [x for x in rows if x["attempts"]]
    tp = sum(len(set(x["sql_tables"]) & set(x["gold_tables"])) for x in rows if x["sql"])
    fp = sum(len(set(x["sql_tables"]) - set(x["gold_tables"])) for x in rows if x["sql"])
    fn = sum(len(set(x["gold_tables"]) - set(x["sql_tables"])) for x in rows if x["sql"])
    rtp = sum(len(set(x["retrieved_tables"]) & set(x["gold_tables"])) for x in rows)
    rfp = sum(len(set(x["retrieved_tables"]) - set(x["gold_tables"])) for x in rows)
    rfn = sum(len(set(x["gold_tables"]) - set(x["retrieved_tables"])) for x in rows)
    lat = [x["timings"]["total_ms"] for x in rows if x["llm_calls"]]           # only uncached runs are timed
    summary = {
        "mode": a.mode, "n": n, "execution_accuracy": round(sum(x["ex"] for x in rows) / n, 4),
        "valid_sql_rate": round(sum(x["status"] in ("ok", "empty") for x in rows) / n, 4),
        "first_try_valid_rate": round(sum(x["first_try_valid"] and x["status"] in ("ok", "empty") for x in rows) / n, 4),
        "self_correction": {"needed": len(needed_fix), "succeeded": sum(x["corrected"] for x in needed_fix),
                            "success_rate": round(sum(x["corrected"] for x in needed_fix) / len(needed_fix), 4) if needed_fix else None},
        "status": dict(Counter(x["status"] for x in rows)),
        "levels": dict(Counter(x["level"] for x in rows)),
        "accuracy_by_level": {lv: round(statistics.mean(x["ex"] for x in rows if x["level"] == lv), 4)
                              for lv in sorted({x["level"] for x in rows})},
        "retrieval_tables": {"recall": round(rtp / (rtp + rfn), 4) if rtp + rfn else None,
                             "precision": round(rtp / (rtp + rfp), 4) if rtp + rfp else None},
        "sql_tables_vs_gold": {"recall": round(tp / (tp + fn), 4) if tp + fn else None,
                               "precision": round(tp / (tp + fp), 4) if tp + fp else None},
        "latency_ms": {"p50": pct(lat, 50), "p95": pct(lat, 95), "n_timed": len(lat)},
        "llm_calls": sum(x["llm_calls"] for x in rows),
    }
    report = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else {}
    report[a.mode] = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "summary": summary, "items": rows}
    OUT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
