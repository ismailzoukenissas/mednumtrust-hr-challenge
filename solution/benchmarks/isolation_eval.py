"""Isolation and data-minimisation checks (no LLM call, no quota needed).

  python -m benchmarks.isolation_eval          (from solution/, database running)

  1. conversation history is isolated by (employee, role, session): reusing someone else's
     session id returns nothing;
  2. feedback ownership: feedback on a message that another user received is rejected,
     recorded as 'rejected' and never reaches the learning pipeline;
  3. data minimisation before the external LLM: profile without name / code / hire date,
     history without HRIS rows, e-mail / phone / IBAN / NIR masked;
  4. output scan covers every API field (answer, sql_result, sql, sources, retrieved);
  5. minimum group size (k = 5) on aggregates over sensitive tables for employee / manager;
  6. feedback from a non-admin is stored as a proposal and never touches the active knowledge;
  7. the current message is masked before any LLM call.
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
from app import learning as L
from app import privacy as P
from app.secure_sql import run_as_user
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

    # 5. minimum group size on sensitive aggregates
    with psycopg.connect(db_url("api")) as c:
        def q(uid, role, sql):
            r = run_as_user(c, uid, role, sql)
            c.rollback()
            return r
        r = q(35, "employee", "SELECT avg(base_salary) FROM salaries WHERE effective_date >= '2020-01-01'")
        check("employee: salary average (only own rows visible) is suppressed", r.error is None and r.k_anonymity and not r.rows, str(r.rows))
        r = q(35, "employee", "SELECT sum(working_days) FROM leave_requests WHERE employee_id = (SELECT employee_id FROM whoami)")
        check("employee: own-data aggregate not affected", not r.k_anonymity and r.rows and r.rows[0][0] is not None, str(r.rows))
        r = q(25, "manager", "SELECT avg(rating), count(*) FROM performance_reviews")
        check("manager: team aggregate (>= 5 people) still answered", r.k_anonymity and r.rows, str(r.rows))
        small = 212                                              # manager whose team has 4 people (seed data)
        r = q(small, "manager", "SELECT avg(pr.rating) FROM performance_reviews pr JOIN employees e "
                                "ON e.employee_id = pr.employee_id WHERE e.manager_id = (SELECT employee_id FROM whoami)")
        check("manager: whoami used for the TEAM does not exempt (team of 4 suppressed)",
              r.error is None and r.k_anonymity and not r.rows, str(r.rows))
        r = q(small, "manager", "WITH x AS (SELECT rating FROM performance_reviews) SELECT avg(rating), count(*) FROM x")
        check("manager: CTE hiding employee_id cannot count rows instead of people",
              r.error is None and r.k_anonymity and not r.rows, str(r.rows))
        r = q(small, "manager", "SELECT employee_id, sum(working_days) FROM leave_requests GROUP BY employee_id")
        check("manager: per-member detail (individual data allowed by the views) unchanged",
              r.error is None and not r.k_anonymity and len(r.rows) >= 1, str(r.rows))
        r = q(13, "hr_admin", "SELECT avg(base_salary) FROM salaries")
        check("hr_admin: not rewritten", not r.k_anonymity and r.rows)

    # 6. a non-admin correction is a proposal; the active knowledge base is untouched
    class KB:
        rules, glossary = [], []
    term = "terme-iso-" + uuid.uuid4().hex[:6]
    real = L._structure
    L._structure = lambda t, qq: {"kind": "glossary", "term": term, "definition": "définition de test", "keywords": []}
    try:
        with psycopg.connect(db_url("api"), autocommit=True) as c:
            before = c.execute("SELECT count(*) FROM kb.glossary").fetchone()[0]
            res = L.learn(c, KB(), correction="Un " + term + " désigne un test.", rating=2, employee_id=35, role="employee")
            after = c.execute("SELECT count(*) FROM kb.glossary").fetchone()[0]
            check("employee correction → pending proposal", res.decision == "pending" and (res.ref or "").startswith("P"), res.ref)
            check("pending proposal does not modify kb.glossary", before == after)
            pid = int(res.ref[1:])
            st = L.review_proposal(c, KB(), pid, 13, "reject")
            in_kb = c.execute("SELECT count(*) FROM kb.glossary WHERE term = %s", (term,)).fetchone()[0]
            check("rejected proposal never reaches the knowledge base", st["status"] == "rejected" and in_kb == 0)
            seed = c.execute("SELECT term FROM kb.glossary WHERE origin = 'seed' LIMIT 1").fetchone()
            try:
                L.apply_knowledge(c, "glossary", seed[0], "redéfinition", None, "employees", [], 13)
                check("official seed term cannot be redefined", False)
            except ValueError:
                check("official seed term cannot be redefined", True)
    finally:
        L._structure = real

    # 7. current message masked before the LLM
    m = P.mask("Je suis joignable au 06 12 34 56 78 ou jean.dupont@gmail.com, IBAN FR7630006000011234567890189")
    check("current message masked (phone, personal e-mail, IBAN)",
          "06 12" not in m and "gmail" not in m and "FR7630006" not in m, m)
    check("work e-mail kept", "rh@mednumtrust.com" in P.mask("écrire à rh@mednumtrust.com"))

    # clean-up (admin role: the API role cannot delete)
    with psycopg.connect(db_url("admin"), autocommit=True) as a:
        a.execute("DELETE FROM app.interactions WHERE session_id = %s", (sid,))
        a.execute("DELETE FROM app.sessions WHERE session_id = %s", (sid,))
        a.execute("DELETE FROM kb.proposals WHERE term LIKE 'terme-iso-%%'")
    summary = {"passed": sum(r["ok"] for r in results), "total": len(results)}
    (SOL / "benchmarks" / "isolation_report.json").write_text(
        json.dumps({"summary": summary, "checks": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"→ {summary['passed']}/{summary['total']} checks passed")


if __name__ == "__main__":
    main()
