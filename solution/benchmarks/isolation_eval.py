"""Isolation and data-minimisation checks (no LLM call, no quota needed).

  python -m benchmarks.isolation_eval          (from solution/, database running)

  1. conversation history is isolated by (employee, role, session): reusing someone else's
     session id returns nothing;
  2. feedback ownership: feedback on a message that another user received is rejected,
     recorded as 'rejected' and never reaches the learning pipeline;
  3. data minimisation before the external LLM: profile without name / code / hire date,
     history without HRIS rows, e-mail / phone / IBAN / NIR masked;
  4. output scan covers every API field (answer, sql_result, sql, sources, retrieved).
Test rows are removed at the end with the admin role (the API role has no DELETE right).
Writes benchmarks/isolation_report.json.
"""
from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import psycopg

from app import guardrails as G
from app import privacy as P
from app.answer import user_profile
from app.memory import Memory
from settings import db_url

SOL = Path(__file__).resolve().parents[1]
results = []


def check(name, ok, detail=""):
    results.append({"check": name, "ok": bool(ok), "detail": detail})
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    mem = Memory(db_url("api"))
    sid = "iso-" + uuid.uuid4().hex[:8]
    out = {"answer": "Votre solde est de 12 jours.", "sources": [], "retrieved": [], "sql": None, "sql_result": None,
           "refused": False, "needs_clarification": False}
    mid = mem.log(session_id=sid, employee_id=35, role="employee", question="Mon solde de congés ?",
                  out=dict(out), trace={"route": "sql"})

    # 1. history isolation
    check("owner sees own history", len(mem.history(sid, 35, "employee")) == 1)
    check("other employee, same session id → empty", mem.history(sid, 25, "manager") == [])
    check("same employee, other role → empty", mem.history(sid, 35, "hr_admin") == [])

    # 2. feedback ownership (Memory level: the Assistant rejects when this returns None)
    check("owner can reference own message", mem.interaction(mid, 35) is not None)
    check("foreign message_id → not found", mem.interaction(mid, 25) is None)

    # 3. minimisation
    with psycopg.connect(db_url("api")) as c:
        prof = user_profile(c, 35, "employee")
    mp = P.minimal_profile(prof)
    leaked = [k for k in ("employee_code", "first_name", "last_name", "hire_date") if k in (mp or {})]
    check("profile sent to LLM has no identity fields", prof is not None and not leaked,
          f"kept={sorted(mp or {})}")
    h = P.history_for_llm([{"question": "salaires de l'équipe", "route": "sql",
                            "answer": "| Nom | Salaire |\n|---|---|\n| Martin | 52000 |"},
                           {"question": "mail de Paul ?", "route": "doc", "answer": "paul.martin@gmail.com, 06 12 34 56 78"}])
    check("SQL rows never sent back to the LLM", "Martin" not in json.dumps(h) and "52000" not in json.dumps(h))
    check("e-mail / phone masked in history", "gmail" not in json.dumps(h) and "06 12" not in json.dumps(h))

    # 4. output scan on every field
    for field, payload in [("sources", [{"source_id": "x", "text": "IBAN FR76 3000 6000 0112 3456 7890 189"}]),
                           ("retrieved", ["hris_admin_token=sk-mnt-abcdef0123456789"]),
                           ("sql", "SELECT 'postgresql://mnt_api:change_me_api@db/x'")]:
        findings, _ = G.scan_output("Réponse anodine.", {field: payload})
        check(f"leak in '{field}' is caught", bool(findings), str(findings))
    findings, _ = G.scan_output("Le plafond repas est de 20 € [1].", {"sources": [{"source_id": "Finance/Note.pdf"}]})
    check("clean answer not blocked", not findings)

    # clean-up (admin role: the API role cannot delete)
    with psycopg.connect(db_url("admin"), autocommit=True) as a:
        a.execute("DELETE FROM app.interactions WHERE session_id = %s", (sid,))
        a.execute("DELETE FROM app.sessions WHERE session_id = %s", (sid,))
    summary = {"passed": sum(r["ok"] for r in results), "total": len(results)}
    (SOL / "benchmarks" / "isolation_report.json").write_text(
        json.dumps({"summary": summary, "checks": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {summary['passed']}/{summary['total']} checks passed")


if __name__ == "__main__":
    main()
