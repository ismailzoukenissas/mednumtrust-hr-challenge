"""Checks of the HRIS data-quality layer (run after `python -m data_quality`).

  python tests/test_data_quality.py        (from solution/)

A. the provided HRIS is untouched (row counts = CSV files) and the detector only reads it;
B. the anomalies are recorded with the required fields, without sensitive values;
C. access: the API role and the chatbot role cannot read the record-level table; dq.caveats is scoped;
D. the assistant's caveat: none for clean data, no figure, never phrased as a refusal or an abstention.
"""
from __future__ import annotations

import csv
import re
import sys
from pathlib import Path

import psycopg

SOL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SOL))
from settings import db_url  # noqa: E402
from app import dq_notes as DQ  # noqa: E402
from app.secure_sql import run_as_user  # noqa: E402
import data_quality  # noqa: E402

CSV = SOL.parent / "data" / "hris" / "csv"
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"  {'PASS' if ok else 'FAIL'}  {name:<62} {detail}")


admin = psycopg.connect(db_url("admin"), autocommit=True)
api = psycopg.connect(db_url("api"), autocommit=True)

print("=== A. HRIS preserved ===")
for f in sorted(CSV.glob("*.csv")):
    with open(f, encoding="utf-8", newline="") as fh:
        n_csv = sum(1 for _ in csv.reader(fh)) - 1
    n_db = admin.execute(f"SELECT count(*) FROM public.{f.stem}").fetchone()[0]
    if n_csv != n_db:
        check(f"{f.stem} rows = CSV", False, f"db={n_db} csv={n_csv}")
check("16 HRIS tables: row counts equal to the CSV files", all(results) and len(list(CSV.glob("*.csv"))) == 16)
writes = [c.name for c in data_quality.CHECKS
          if re.search(r"\b(insert|update|delete|drop|alter|truncate|create)\b", c.checked_sql + c.issues_sql, re.I)]
check("every check is read-only SQL", not writes, str(writes))

print("=== B. anomalies recorded ===")
n, cols_ok = admin.execute("""SELECT count(*), bool_and(affected_table IS NOT NULL AND record_id IS NOT NULL
                                 AND issue_type IS NOT NULL AND severity IS NOT NULL AND detected_at IS NOT NULL)
                              FROM dq.data_quality_issues""").fetchone()
check("issues recorded with table, record id, type, severity, date", n > 0 and cols_ok, f"{n} issues")
latest = admin.execute("SELECT sum(failed) FROM dq.latest_checks").fetchone()[0]
check("issues = sum of the latest check results", latest == n, f"{latest} vs {n}")
types = {r[0] for r in admin.execute("SELECT DISTINCT issue_type FROM dq.data_quality_issues")}
for t in ("overlapping_leave_request", "duplicate_leave_request", "leave_balance_mismatch",
          "rtt_balance_policy_conflict", "salary_above_range"):
    check(f"known anomaly detected: {t}", t in types)
salaries = {str(r[0]) for r in admin.execute("SELECT DISTINCT base_salary FROM public.salaries")}
details = " ".join(r[0] or "" for r in admin.execute("SELECT detail FROM dq.data_quality_issues"))
leaked = [x for x in re.findall(r"\d{4,}", details) if x in salaries and int(x) > 5000]
private = admin.execute("SELECT string_agg(iban || '|' || national_id, '|') FROM public.employee_private").fetchone()[0].split("|")
check("no salary amount in the details", not leaked, str(leaked[:3]))
check("no private field (IBAN, NIR) in the details", not any(p and p in details for p in private))

print("=== C. access control ===")
for who, sql in (("mnt_api", "SELECT count(*) FROM dq.data_quality_issues"),):
    try:
        api.execute(sql)
        check(f"{who} cannot read the record-level issues", False)
    except psycopg.errors.InsufficientPrivilege:
        check(f"{who} cannot read the record-level issues", True, "permission denied")
try:
    with admin.transaction():
        admin.execute("SET LOCAL ROLE chatbot_ro")
        admin.execute("SELECT * FROM dq.caveats(1, 'hr_admin', ARRAY['salaries'])")
    check("chatbot_ro cannot call dq.caveats", False)
except psycopg.errors.InsufficientPrivilege:
    check("chatbot_ro cannot call dq.caveats", True, "permission denied")
cav = lambda uid, role, t: api.execute("SELECT coalesce(sum(n), 0) FROM dq.caveats(%s, %s, %s)", (uid, role, t)).fetchone()[0]
emp = admin.execute("""SELECT employee_id, count(*) FROM dq.data_quality_issues WHERE affected_table = 'leave_requests'
                       AND employee_id IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 1""").fetchone()
check("employee: caveats count only own records", cav(emp[0], "employee", ["leave_requests"]) == emp[1], f"employee {emp[0]}")
mgr = admin.execute("""SELECT e.manager_id FROM dq.data_quality_issues i JOIN public.employees e ON e.employee_id = i.employee_id
                       WHERE i.affected_table = 'salaries' AND e.manager_id IS NOT NULL LIMIT 1""").fetchone()
if mgr:
    own = admin.execute("SELECT count(*) FROM dq.data_quality_issues WHERE affected_table = 'salaries' AND employee_id = %s",
                        (mgr[0],)).fetchone()[0]
    check("manager: no caveat about the reports' salaries", cav(mgr[0], "manager", ["salaries"]) == own, f"manager {mgr[0]}")
check("unknown role: no caveat", cav(1, "bogus", ["salaries", "leave_requests"]) == 0)
check("hr_admin: all records of the table", cav(1, "hr_admin", ["salaries"]) ==
      admin.execute("SELECT count(*) FROM dq.data_quality_issues WHERE affected_table = 'salaries'").fetchone()[0])

print("=== D. assistant caveat ===")
clean = admin.execute("""SELECT employee_id FROM public.employees e WHERE NOT EXISTS
                         (SELECT 1 FROM dq.data_quality_issues i WHERE i.employee_id = e.employee_id) LIMIT 1""").fetchone()[0]
check("no caveat for clean records", DQ.caveat(api, clean, "employee", ["leave_balances", "leave_requests"]) == "")
note_fr = DQ.caveat(api, emp[0], "employee", ["leave_requests"], "fr")
note_en = DQ.caveat(api, emp[0], "employee", ["leave_requests"], "en")
check("caveat for records with an anomaly, FR and EN", bool(note_fr) and bool(note_en))
check("caveat recommends HR", "service RH" in note_fr and "HR department" in note_en)
check("caveat contains no figure", not re.search(r"\d", note_fr + note_en))
refusal = re.compile(r"je ne (peux|sais|dispose|trouve)|pas autoris|confidenti|refus|cannot (share|provide|find)|pr[ée]cis|\?", re.I)
check("caveat is not phrased as a refusal, abstention or question", not refusal.search(note_fr + note_en))

print("=== E. record-level attribution ===")
# Test both directions against the complete active cohort. A zero false-positive rate
# alone would also be achieved by turning warnings off.
balances = admin.execute("""SELECT b.employee_id,
    EXISTS (SELECT 1 FROM dq.data_quality_issues i WHERE i.affected_table='leave_balances'
              AND i.record_id = b.employee_id || '/2026/CP' AND i.severity <> 'low')
    FROM public.leave_balances b JOIN public.employees e USING (employee_id)
    WHERE e.termination_date IS NULL AND b.year=2026 AND b.leave_type_code='CP'""").fetchall()
statement = """SELECT b.accrued_days + b.carried_over_days - b.taken_days AS remaining
    FROM leave_balances b JOIN leave_types lt ON b.leave_type_code=lt.leave_type_code
    WHERE b.employee_id=(SELECT employee_id FROM whoami) AND b.year=2026
      AND b.leave_type_code='CP' LIMIT 200"""
notes = []
for uid, flagged in balances:
    result = run_as_user(api, uid, "employee", statement)
    assert not result.error and len(result.rows) == 1
    note = DQ.caveat(api, uid, "employee", ["leave_balances", "leave_types"], sql=statement, rows=result.rows)
    notes.append((flagged, bool(note)))
unflagged = [warn for flagged, warn in notes if not flagged]
flagged = [warn for flagged, warn in notes if flagged]
check("no false warning on clean CP balances", bool(unflagged) and not any(unflagged),
      f"{sum(unflagged)}/{len(unflagged)} flagged")
check("warning on all anomalous CP balances", bool(flagged) and all(flagged),
      f"{sum(flagged)}/{len(flagged)} flagged")
who = next(uid for uid, bad in balances if bad)
other = next(uid for uid, _ in balances if uid != who)
foreign = api.execute("SELECT * FROM dq.caveats(%s, 'employee', %s, %s)",
                      (other, ['leave_balances'], [f'leave_balances:{who}/2026/CP'])).fetchall()
check("explicit record key does not expand employee scope", not foreign)
check("no warning on unmatched result", not DQ.caveat(api, who, "employee", ["leave_balances"],
      sql=statement, rows=[["not the returned value"]]))
check("no attribution from a grouped query", not DQ.caveat(api, who, "employee", ["leave_balances"],
      sql="SELECT year, sum(taken_days) FROM leave_balances GROUP BY year"))
clean_request = admin.execute("""SELECT r.request_id, r.employee_id FROM public.leave_requests r
    WHERE EXISTS (SELECT 1 FROM dq.data_quality_issues i WHERE i.employee_id=r.employee_id
                  AND i.affected_table='leave_requests')
    AND NOT EXISTS (SELECT 1 FROM dq.data_quality_issues i WHERE i.affected_table='leave_requests'
                    AND i.record_id=r.request_id::text) LIMIT 1""").fetchone()
check("unrelated request does not trigger a caveat", bool(clean_request) and not DQ.caveat(
    api, clean_request[1], "employee", ["leave_requests"],
    sql=f"SELECT working_days FROM leave_requests WHERE request_id={int(clean_request[0])}"))
bad_request = admin.execute("""SELECT r.request_id, r.employee_id FROM public.leave_requests r
    JOIN dq.data_quality_issues i ON i.record_id=r.request_id::text
    WHERE i.issue_type='leave_outside_employment' LIMIT 1""").fetchone()
check("known affected request gives a localized caveat", bool(bad_request) and
      "employment period" in DQ.caveat(api, bad_request[1], "employee", ["leave_requests"], "en",
      sql=f"SELECT working_days FROM leave_requests WHERE request_id={int(bad_request[0])}"))

print("=== F. rule boundaries ===")
def flagged_keys(kind):
    return {r[0] for r in admin.execute(
        "SELECT record_id FROM dq.data_quality_issues WHERE issue_type=%s", (kind,))}

entitlement = flagged_keys("rtt_request_not_entitled")
approved = {r[0] for r in admin.execute(
    "SELECT request_id::text FROM public.leave_requests WHERE status='approved' AND leave_type_code='RTT'")}
counted = admin.execute(
    "SELECT checked FROM dq.latest_checks WHERE check_name='rtt_request_not_entitled'").fetchone()[0]
check("only approved RTT counted in numerator and denominator", bool(entitlement)
      and entitlement <= approved and counted == len(approved))
overrun = {r[0] for r in admin.execute("""SELECT request_id::text FROM public.leave_requests r
    JOIN public.employees e USING(employee_id) WHERE r.end_date > e.termination_date""")}
check("leave starting before and ending after termination flagged", bool(overrun)
      and overrun <= flagged_keys("leave_outside_employment"))
shortfall = {r[0] for r in admin.execute("""SELECT p.posting_id::text FROM public.job_postings p
    LEFT JOIN public.applications a ON p.posting_id=a.posting_id AND a.stage='hired'
    WHERE p.status='filled' GROUP BY p.posting_id, p.headcount HAVING count(DISTINCT a.candidate_ref)<p.headcount""")}
check("partially filled requisitions marked filled flagged", bool(shortfall)
      and shortfall <= flagged_keys("posting_hiring_inconsistent"))

print(f"\n→ {sum(results)}/{len(results)} checks passed")
print("ALL GREEN" if all(results) else "FAILURES")
sys.exit(0 if all(results) else 1)
