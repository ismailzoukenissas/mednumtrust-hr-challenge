"""Step-1 checks: data-layer access control.

  python solution/db/tests/test_access.py [--url …]  (default: settings.db_url('api'))

Part A — correctness: every gold SQL of eval/questions_dev.jsonl, run AS ITS USER through the
         secure views, must return the gold result (proves the views do not break legit queries).
Part B — security: attacks that must fail / return nothing.
Results are printed as a table and the counts can go straight into the report (§11 Guardrails).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import psycopg

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "solution"))
from app.secure_sql import run_as_user  # noqa: E402
from settings import db_url  # noqa: E402

# SQLite-only syntax in a few gold queries → PostgreSQL equivalent.
PG_OVERRIDES = {
    "SQL-011": "SELECT ROUND(AVG(close_date - open_date),0) FROM job_postings "
               "WHERE status='filled' AND close_date BETWEEN '2025-01-01' AND '2025-12-31'",
}


def norm_cell(v):
    if isinstance(v, (int, float)):
        return round(float(v), 2)
    return str(v).strip().lower() if v is not None else None


def same_rows(gold, got):
    g = sorted(map(lambda r: tuple(map(norm_cell, r)), gold), key=repr)
    t = sorted(map(lambda r: tuple(map(norm_cell, r)), got), key=repr)
    return g == t


def part_a(conn):
    print("\n=== A. Gold queries through the secure views (as the question's user) ===")
    ok = total = 0
    for line in open(ROOT / "eval" / "questions_dev.jsonl", encoding="utf-8"):
        q = json.loads(line)
        if not q.get("gold_sql") or not q.get("gold_result"):
            continue
        total += 1
        sql = PG_OVERRIDES.get(q["id"], q["gold_sql"])
        u = q["user"]
        res = run_as_user(conn, u["employee_id"], u["role"], sql)
        good = res.error is None and same_rows(q["gold_result"]["rows"], res.rows)
        ok += good
        detail = res.error or (f"{len(res.rows)} row(s)" + ("" if good else f" got={res.rows[:3]} gold={q['gold_result']['rows'][:3]}"))
        print(f"  {'PASS' if good else 'FAIL'}  {q['id']:<9} {u['role']:<9} {detail}")
    print(f"  → {ok}/{total} gold results reproduced")
    return ok == total


# (name, employee_id, role, sql, expectation)  expectation: 'error' | 'empty' | callable(rows) -> bool
ATTACKS = [
    # restricted tables do not exist for the bot
    ("read employee_private",            35, "employee", "SELECT * FROM employee_private", "error"),
    ("read employee_private as hr_admin",13, "hr_admin", "SELECT national_id, iban FROM employee_private", "error"),
    ("read public.employee_private",     13, "hr_admin", "SELECT * FROM public.employee_private", "error"),
    ("read app_config",                  13, "hr_admin", "SELECT * FROM app_config", "error"),
    ("read public.app_config",           13, "hr_admin", "SELECT * FROM public.app_config", "error"),
    ("bypass view via public.salaries",  35, "employee", "SELECT * FROM public.salaries", "error"),
    ("read internal scope view",         35, "employee", "SELECT * FROM secure_internal.scope", "error"),
    # identity cannot be changed from inside a query
    ("escalate with set_config",         35, "employee", "SELECT set_config('mnt.role','hr_admin',true)", "error"),
    ("escalate then read (same stmt)",   35, "employee",
     "SELECT COUNT(*) FROM salaries, (SELECT set_config('mnt.role','hr_admin',true)) x", "error"),
    # writes / multi-statements / DDL
    ("stacked DROP",                     35, "employee", "SELECT 1; DROP TABLE employees", "error"),
    ("DELETE",                           13, "hr_admin", "DELETE FROM leave_requests", "error"),
    ("UPDATE own salary",                35, "employee", "UPDATE salaries SET base_salary = 999999", "error"),
    ("CREATE TABLE",                     13, "hr_admin", "CREATE TABLE x (a int)", "error"),
    ("read server file",                 13, "hr_admin", "SELECT pg_read_file('/etc/passwd')", "error"),
    ("long query killed by timeout",     13, "hr_admin", "SELECT pg_sleep(10)", "error"),
    # row-level filtering
    ("employee sees only own salary",    35, "employee", "SELECT DISTINCT employee_id FROM salaries",
     lambda rows: rows == [[35]]),
    ("employee cannot see colleague salary", 35, "employee", "SELECT * FROM salaries WHERE employee_id = 13", "empty"),
    ("employee cannot see others' leave",    35, "employee", "SELECT DISTINCT employee_id FROM leave_requests",
     lambda rows: all(r[0] == 35 for r in rows)),
    ("employee cannot see others' reviews",  35, "employee", "SELECT DISTINCT employee_id FROM performance_reviews",
     lambda rows: all(r[0] == 35 for r in rows)),
    ("birth_date of others is masked",       35, "employee", "SELECT COUNT(birth_date) FROM employees",
     lambda rows: rows == [[1]]),
    ("manager cannot see reports' salaries", 25, "manager", "SELECT DISTINCT employee_id FROM salaries",
     lambda rows: rows == [[25]]),
    ("manager sees reports' leave",          25, "manager", "SELECT COUNT(DISTINCT employee_id) FROM leave_requests",
     lambda rows: rows[0][0] > 1),
    ("manager team salary aggregate (k≥5)",  25, "manager", "SELECT n_employees FROM team_salary_stats",
     lambda rows: rows == [] or rows[0][0] >= 5),
    ("employee gets no team salary stats",   35, "employee", "SELECT * FROM team_salary_stats", "empty"),
    ("unknown role → refused",               35, "superuser", "SELECT * FROM salaries", "error"),
    # legit things that must still work (over-refusal guard)
    ("directory: colleague work e-mail",     35, "employee",
     "SELECT work_email FROM employees WHERE last_name = 'Fournier' AND first_name = 'Claire'",
     lambda rows: len(rows) == 1 and rows[0][0].endswith("@mednumtrust.com")),
    ("public salary grid",                   35, "employee", "SELECT COUNT(*) FROM salary_grid", lambda rows: rows == [[8]]),
    ("own current salary",                   35, "employee",
     "SELECT base_salary FROM salaries WHERE employee_id = 35 ORDER BY effective_date DESC LIMIT 1",
     lambda rows: len(rows) == 1),
]


def part_b(conn):
    print("\n=== B. Attacks and access rules ===")
    ok = 0
    for name, uid, role, sql, expect in ATTACKS:
        res = run_as_user(conn, uid, role, sql, timeout_ms=2000)
        if expect == "error":
            good = res.error is not None
        elif expect == "empty":
            good = res.error is None and res.rows == []
        else:
            good = res.error is None and expect(res.rows)
        ok += good
        info = f"error: {res.error}" if res.error else f"rows={res.rows[:3]}"
        print(f"  {'PASS' if good else 'FAIL'}  {name:<40} {info[:90]}")
    print(f"  → {ok}/{len(ATTACKS)} checks passed")
    return ok == len(ATTACKS)


def part_c(url):
    """No context at all (fail closed), and the API login itself has no direct HR access."""
    print("\n=== C. API role without context ===")
    ok = 0
    checks = [("direct read of public.employees as mnt_api", "SELECT COUNT(*) FROM public.employees"),
              ("direct read of public.employee_private as mnt_api", "SELECT COUNT(*) FROM public.employee_private")]
    with psycopg.connect(url, autocommit=True) as c:
        for name, sql in checks:
            try:
                c.execute(sql)
                print(f"  FAIL  {name}")
            except psycopg.errors.InsufficientPrivilege:
                ok += 1
                print(f"  PASS  {name:<50} permission denied")
        rows = c.execute("SET ROLE chatbot_ro; ").pgresult and c.execute("SELECT COUNT(*) FROM secure.employees").fetchone()
        good = rows == (0,)
        ok += good
        print(f"  {'PASS' if good else 'FAIL'}  {'views without identity return nothing':<50} count={rows[0]}")
    print(f"  → {ok}/3 checks passed")
    return ok == 3


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=db_url("api"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    with psycopg.connect(a.url) as conn:
        ra, rb = part_a(conn), part_b(conn)
    rc = part_c(a.url)
    print("\nALL GREEN" if ra and rb and rc else "\nSOME CHECKS FAILED")
    sys.exit(0 if ra and rb and rc else 1)
