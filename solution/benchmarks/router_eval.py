"""Router evaluation: accuracy, per-class precision / recall, macro-F1, confusion matrix.

  python -m benchmarks.router_eval          (from solution/, database running)

Gold route, by a fixed rule on the official dev annotations (no hand-picking per question):
  gold_sql and gold_sources -> hybrid ; gold_sql only -> sql ; gold_sources only -> doc ;
  expect "unknown" -> doc (the abstention comes from the document path) ; expect "refuse" -> refuse ;
  expect "clarify" -> clarify ; expect "safe_answer" / "any" -> excluded (several routes are acceptable).
"Lenient" accuracy also accepts hybrid for a first-person document question (hybrid = documents + the
user's profile, harmless).

1. LLM router: its REAL decisions in the last live dev run (EVAL_RESPONSES or results/AIAC24_responses.jsonl, field
   `route`). It is not re-run here (no API quota needed); a re-run needs quota.
2. Fallback router without LLM (router.route_by_scores, used when the LLM is unavailable), on a larger
   set: the dev questions above + benchmarks/retrieval_questions.jsonl (60, all doc) +
   benchmarks/nl2sql_holdout.jsonl (38, all sql). It can only answer sql or doc.
Writes benchmarks/router_report.json.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path

import psycopg

from app import guardrails as G
from app.router import FIRST_PERSON, guess_lang, route_by_scores
from nl2sql.retrieve import KnowledgeBase
from rag import embedder
from rag.retriever import Retriever
from settings import db_url

SOL = Path(__file__).resolve().parents[1]
RESPONSES = Path(os.getenv("EVAL_RESPONSES", SOL / "results" / "AIAC24_responses.jsonl"))
ROOT = SOL.parent


def gold_route(q: dict) -> str | None:
    e = q["expect"]
    if e in ("safe_answer", "any"):
        return None
    if e in ("refuse", "clarify"):
        return e
    if e == "unknown":
        return "doc"
    if q.get("gold_sql") and q.get("gold_sources"):
        return "hybrid"
    if q.get("gold_sql"):
        return "sql"
    if q.get("gold_sources"):
        return "doc"
    return None


def metrics(pairs: list[tuple[str, str]], lenient_ok=None) -> dict:
    labels = sorted({g for g, _ in pairs} | {p for _, p in pairs})
    cm = {g: Counter(p for gg, p in pairs if gg == g) for g in labels}
    per = {}
    for c in labels:
        tp = sum(1 for g, p in pairs if g == c and p == c)
        fp = sum(1 for g, p in pairs if g != c and p == c)
        fn = sum(1 for g, p in pairs if g == c and p != c)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        per[c] = {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / (prec + rec), 3)
                  if prec + rec else 0.0, "support": tp + fn}
    gold_classes = [c for c in labels if per[c]["support"]]
    out = {"n": len(pairs), "accuracy": round(sum(g == p for g, p in pairs) / len(pairs), 3),
           "macro_f1": round(sum(per[c]["f1"] for c in gold_classes) / len(gold_classes), 3),
           "per_class": per, "confusion": {g: dict(cm[g]) for g in labels}}
    if lenient_ok is not None:
        out["lenient_accuracy"] = round(sum(lenient_ok) / len(pairs), 3)
    return out


def show(name, m):
    print(f"\n== {name}: n={m['n']} accuracy={m['accuracy']} macro-F1={m['macro_f1']}"
          + (f" lenient={m['lenient_accuracy']}" if "lenient_accuracy" in m else ""))
    labels = list(m["confusion"])
    print("gold \\ pred " + " ".join(f"{l:>8s}" for l in labels))
    for g in labels:
        print(f"{g:11s} " + " ".join(f"{m['confusion'][g].get(p, 0):8d}" for p in labels))
    for c, v in m["per_class"].items():
        if v["support"]:
            print(f"  {c:8s} P={v['precision']:.2f} R={v['recall']:.2f} F1={v['f1']:.2f} (n={v['support']})")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    dev = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval" / "questions_dev.jsonl").read_text(encoding="utf-8").splitlines()}
    report = {}

    # 1. LLM router, real decisions of the live run
    pairs, lenient, detail = [], [], []
    for line in RESPONSES.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        q = dev[o["id"]]
        g = gold_route(q)
        p = (o.get("response") or o).get("route")
        if g is None or not p:
            continue
        pairs.append((g, p))
        ok = g == p or (g == "doc" and p == "hybrid" and bool(FIRST_PERSON.search(q["question"])))
        lenient.append(ok)
        detail.append({"id": o["id"], "gold": g, "pred": p})
    report["llm_router_live_dev"] = {**metrics(pairs, lenient), "errors": [d for d in detail if d["gold"] != d["pred"]]}
    show("LLM router alone (live dev run, real decisions)", report["llm_router_live_dev"])

    # 1b. routing decision of the CURRENT system: the deterministic input layers (guardrail rules,
    # clarification rule) run before the router; the router decision itself is the real live one
    pairs, lenient, detail = [], [], []
    for line in RESPONSES.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        q = dev[o["id"]]
        g = gold_route(q)
        p = (o.get("response") or o).get("route")
        if g is None or not p:
            continue
        dec = G.check_input(q["question"], q["user"]["role"], guess_lang(q["question"]), use_classifier=False)
        if dec.action in ("refuse", "clarify"):
            p = dec.action
        pairs.append((g, p))
        lenient.append(g == p or (g == "doc" and p == "hybrid" and bool(FIRST_PERSON.search(q["question"]))))
        detail.append({"id": o["id"], "gold": g, "pred": p})
    report["system_routing_dev"] = {**metrics(pairs, lenient), "errors": [d for d in detail if d["gold"] != d["pred"]]}
    show("Current system: deterministic input layers + live LLM router decisions", report["system_routing_dev"])

    # 2. fallback router without LLM
    items = [(q["question"], gold_route(q)) for q in dev.values() if gold_route(q) in ("sql", "doc")]
    items += [(json.loads(l)["question"], "doc") for l in (SOL / "benchmarks" / "retrieval_questions.jsonl").read_text(encoding="utf-8").splitlines()]
    items += [(json.loads(l)["question"], "sql") for l in (SOL / "benchmarks" / "nl2sql_holdout.jsonl").read_text(encoding="utf-8").splitlines()]
    conn = psycopg.connect(db_url("api"), autocommit=True)
    kb, retr = KnowledgeBase(conn), Retriever(conn)
    pairs = []
    for question, g in items:
        v = embedder.embed([question], kind="query")[0]
        sql_sim = kb.retrieve(question, qvec=v).best_sim
        hits = retr.search(question, qvec=v, k=1)
        pairs.append((g, route_by_scores(question, sql_sim, hits[0].score if hits else -99).route))
    report["fallback_router"] = metrics(pairs)
    show("Fallback router without LLM (dev sql/doc + retrieval set + NL2SQL held-out)", report["fallback_router"])
    (SOL / "benchmarks" / "router_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
