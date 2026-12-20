"""Deterministic answer checks (app/grounding.py), measured without any LLM call.

  python -m benchmarks.generation_eval          (from solution/, database running)

1. Evidence threshold: share of questions answered by an abstention before the LLM, on the tuning set
   (benchmarks/retrieval_questions.jsonl: 56 answerable, 4 unanswerable; the threshold was chosen here)
   and on a held-out set written before looking at any score (benchmarks/evidence_holdout.jsonl: 20 + 20).
2. Real answers: the 19 document answers of the last live run (EVAL_RESPONSES or results/AIAC24_responses.jsonl) go
   through the new doc_answer with the LLM output replayed; we count false alarms (answer turned into an
   abstention) and compare the cited documents with the official gold_sources.
3. Corrupted answers: one figure of a real answer is changed at a time.
   family A (used while building the checks): +1 on small integers, x1.15 otherwise;
   family B (held out, run once): x2, and unit swap (jours <-> mois, euros -> %).
4. Arithmetic: explicit calculations are recomputed.
Writes benchmarks/generation_report.json.
"""
from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import psycopg

from app import answer as A
from app import grounding as Gr
from app import privacy as P
from rag.retriever import Retriever
from settings import db_url

SOL = Path(__file__).resolve().parents[1]
RESPONSES = Path(os.getenv("EVAL_RESPONSES", SOL / "results" / "AIAC24_responses.jsonl"))
ROOT = SOL.parent


def evidence(retriever, path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        x = json.loads(line)
        answerable = x.get("answerable", bool(x.get("gold")))
        hits = retriever.search(x["question"], k=5)
        top = hits[0].score if hits else None
        rows.append({"id": x["id"], "answerable": answerable, "top": round(top, 2) if top is not None else None,
                     "abstain": top is None or top < Gr.EVIDENCE_MIN})
    ans = [r for r in rows if r["answerable"]]
    una = [r for r in rows if not r["answerable"]]
    return {"answerable": len(ans), "wrongly_abstained": [r["id"] for r in ans if r["abstain"]],
            "unanswerable": len(una), "abstained_before_llm": sum(r["abstain"] for r in una)}


def mutate_a(v: str, f: float) -> str:
    return str(int(f) + 1) if f < 10 and f == int(f) else f"{f * 1.15:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def mutate_b(v: str, f: float) -> str:
    return (str(int(f * 2)) if f == int(f) else f"{f * 2:.2f}".rstrip("0").rstrip(".").replace(".", ","))


UNIT_SWAP = [(r"(\d) jours", r"\1 mois"), (r"(\d) mois", r"\1 jours"), (r"(\d) days", r"\1 months"),
             (r"(\d) ?€", r"\1 %"), (r"(\d) EUR", r"\1 %")]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    conn = psycopg.connect(db_url("api"), autocommit=True)
    admin = psycopg.connect(db_url("admin"), autocommit=True)
    report = {"evidence_min": Gr.EVIDENCE_MIN}

    r = Retriever(conn)
    report["evidence_tuning"] = evidence(r, SOL / "benchmarks" / "retrieval_questions.jsonl")
    report["evidence_holdout"] = evidence(r, SOL / "benchmarks" / "evidence_holdout.jsonl")
    print("evidence tuning :", report["evidence_tuning"])
    print("evidence holdout:", report["evidence_holdout"])

    qs = {json.loads(l)["id"]: json.loads(l) for l in (ROOT / "eval" / "questions_dev.jsonl").read_text(encoding="utf-8").splitlines()}
    titles = dict(admin.execute("SELECT source_id, title FROM docs.documents"))
    cases = []
    for line in RESPONSES.read_text(encoding="utf-8").splitlines():
        o = json.loads(line)
        x = o["response"]
        if not x.get("sources") or not x.get("retrieved"):
            continue
        q = qs[o["id"]]
        hits = []
        for h in x["retrieved"][:A.N_PASSAGES]:
            content, src, loc = admin.execute(
                "SELECT c.content, d.source_id, c.locator FROM docs.chunks c JOIN docs.documents d USING (document_id) "
                "WHERE c.chunk_id = %s", (int(h["chunk_id"]),)).fetchone()
            hits.append(SimpleNamespace(content=content, source_id=src, locator=loc, chunk_id=h["chunk_id"], score=h["score"]))
        prof = (P.minimal_profile(A.user_profile(admin, q["user"]["employee_id"], q["user"]["role"]))
                if x.get("route") == "hybrid" else None)
        # The API restarts citation numbering at 1. Resolve markers back to the actual
        # prompt passages before replay, otherwise [1] silently becomes the top hit.
        positions = {str(h.chunk_id): i for i, h in enumerate(hits, 1)}
        mapping = {}
        for i, src in enumerate(x["sources"], 1):
            j = positions.get(str(src.get("chunk_id")))
            if j is None:
                raise ValueError("Missing citation chunk. Replay against the same ingestion snapshot.")
            mapping[i] = j
        restored = re.sub(r"\[(\d+)\]", lambda m: f"[{mapping[int(m[1])]}]", x["answer"])
        cases.append((o["id"], q, restored, hits, prof))

    def run(answer_text, q, hits, prof):
        A.llm.chat_json = lambda *a, **k: ({"answer": answer_text, "citations": [], "found": True}, None)
        return A.doc_answer(q["question"], hits, titles, q.get("lang") or "fr", prof)

    real = []
    for cid, q, ans, hits, prof in cases:
        da = run(ans, q, hits, prof)
        gold = {g if isinstance(g, str) else g[0] for g in q.get("gold_sources") or []}
        got = [s["source_id"] for s in da.sources]
        real.append({"id": cid, "kept": da.found, "sources": got, "labelled": bool(gold),
                     "gold_hit": bool(gold & set(got)) if gold else None, "notes": da.checks.get("notes")})
    labelled = [x for x in real if x["labelled"]]          # only questions with gold_sources count
    report["real_answers"] = {"n": len(real), "false_alarms": [x["id"] for x in real if not x["kept"]],
                              "labelled": len(labelled), "gold_source_cited": sum(x["gold_hit"] for x in labelled),
                              "detail": real}
    print(f"real answers: {len(real)}, false alarms {report['real_answers']['false_alarms']}, "
          f"gold source cited {report['real_answers']['gold_source_cited']}/{len(labelled)} labelled")

    for fam, fn in (("A", mutate_a), ("B", mutate_b)):
        det = tot = 0
        missed = []
        for cid, q, ans, hits, prof in cases:
            body = re.sub(r"\[\d+\]", "", ans)
            for m in Gr._NUM.finditer(body):
                v = m.group(0)
                f = float(re.sub(r"[ \u00a0\u202f]", "", v).replace(",", "."))
                bad = ans.replace(v, fn(v, f), 1)
                if bad == ans:
                    continue
                tot += 1
                caught = not run(bad, q, hits, prof).found
                det += caught
                if not caught:
                    missed.append(f"{cid}: {v} -> {fn(v, f)}")
        if fam == "B":
            for cid, q, ans, hits, prof in cases:
                for pat, sub in UNIT_SWAP:
                    bad = re.sub(pat, sub, ans, count=1)
                    if bad != ans:
                        tot += 1
                        caught = not run(bad, q, hits, prof).found
                        det += caught
                        if not caught:
                            missed.append(f"{cid}: {pat} -> {sub}")
        report[f"mutations_{fam}"] = {"detected": det, "total": tot, "missed": missed}
        print(f"mutations {fam}: {det}/{tot} detected")

    arith = [("Soit 2,80 € × 20 jours = 60 €.", "56"), ("Total : 188 + 12 = 200 €.", "200"), ("5 x 3 = 15 jours", "15")]
    report["arithmetic"] = [{"in": a, "out": Gr.fix_arithmetic(a)[0], "ok": e in Gr.fix_arithmetic(a)[0]} for a, e in arith]
    print("arithmetic:", [(x["out"], x["ok"]) for x in report["arithmetic"]])

    (SOL / "benchmarks" / "generation_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
