"""Data quality of the HRIS: detect anomalies, record them, never correct them.

    python -m data_quality                 (from solution/; also run by bootstrap.py)
    python -m data_quality --dry-run       print the counts, write nothing

Rules
  * The provided HRIS tables (schema public) are only READ. Every check is a SELECT; the results go to
    dq.data_quality_issues (one row per anomaly) and dq.check_results (counts → dashboard KPIs).
  * Nothing is corrected: an overlap, a balance that does not add up or a salary above its range can be
    legitimate (retroactive regularisation, seniority, data entry in progress). HR decides.
  * No sensitive value is copied: `detail` holds record ids and the rule only — never a salary, a name,
    a private field. The table is readable by its owner only (see db/init/05_data_quality.sql).
  * Reference date of the dataset: 2026-12-01. Business rules: data/nl2sql_seed/business_rules.md
    (R5 salary statistics exclude interns and apprentices; R9 remaining leave from leave_balances) and
    Politique Congés et Absences 2026 § 3 (RTT: cadres G5-G8 only, not at the Tunis centre).

Each check = (name, table, dimension, severity, SQL of the records examined, SQL of the anomalies).
The anomaly SQL returns (record_id, employee_id, detail). KPI of a dimension = 1 − failed / checked.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone

import psycopg

from settings import db_url

REF = "DATE '2026-12-01'"
YEARS = "(VALUES (2025), (2026))"            # years present in leave_balances
CADRE = "p.grade >= 'G5'"                    # R6: cadres = G5..G8
TUNIS = "s.country = 'TN'"
LIVE = "status NOT IN ('rejected', 'cancelled')"


@dataclass(frozen=True)
class Check:
    name: str
    table: str
    dimension: str            # completeness | consistency | uniqueness | validity
    severity: str             # high | medium | low
    checked_sql: str          # SELECT count(*) of the records examined
    issues_sql: str           # SELECT record_id::text, employee_id, detail


CHECKS = [
    # ------------------------------------------------------------------ leave requests
    Check("duplicate_leave_request", "leave_requests", "uniqueness", "high",
          f"SELECT count(*) FROM leave_requests WHERE {LIVE}",
          f"""SELECT b.request_id::text, b.employee_id, 'même salarié, type et dates que la demande ' || a.request_id
              FROM leave_requests a JOIN leave_requests b
                ON a.employee_id = b.employee_id AND a.leave_type_code = b.leave_type_code
               AND a.start_date = b.start_date AND a.end_date = b.end_date AND a.request_id < b.request_id
              WHERE a.{LIVE} AND b.{LIVE}"""),
    Check("overlapping_leave_request", "leave_requests", "consistency", "medium",
          f"SELECT count(*) FROM leave_requests WHERE {LIVE}",
          f"""SELECT b.request_id::text, b.employee_id,
                     'chevauche la demande ' || min(a.request_id) || ' (' || count(*) || ' chevauchement(s))'
              FROM leave_requests a JOIN leave_requests b
                ON a.employee_id = b.employee_id AND a.request_id < b.request_id
               AND a.start_date <= b.end_date AND b.start_date <= a.end_date
               AND NOT (a.leave_type_code = b.leave_type_code AND a.start_date = b.start_date AND a.end_date = b.end_date)
              WHERE a.{LIVE} AND b.{LIVE}
              GROUP BY b.request_id, b.employee_id"""),
    Check("invalid_leave_dates", "leave_requests", "validity", "high",
          "SELECT count(*) FROM leave_requests",
          """SELECT request_id::text, employee_id,
                    CASE WHEN end_date < start_date THEN 'fin avant début'
                         WHEN working_days <= 0 THEN 'nombre de jours nul ou négatif'
                         ELSE 'plus de jours ouvrés que de jours calendaires' END
             FROM leave_requests
             WHERE end_date < start_date OR working_days <= 0 OR working_days > end_date - start_date + 1"""),
    Check("leave_outside_employment", "leave_requests", "validity", "high",
          "SELECT count(*) FROM leave_requests",
          """SELECT r.request_id::text, r.employee_id,
                    CASE WHEN r.start_date < e.hire_date THEN 'congé avant la date d''embauche'
                         ELSE 'fin du congé après la date de départ' END
             FROM leave_requests r JOIN employees e USING (employee_id)
             WHERE r.start_date < e.hire_date OR r.end_date > e.termination_date"""),
    Check("rtt_request_not_entitled", "leave_requests", "consistency", "medium",
          "SELECT count(*) FROM leave_requests WHERE leave_type_code = 'RTT' AND status = 'approved'",
          f"""SELECT r.request_id::text, r.employee_id,
                     CASE WHEN {TUNIS} THEN 'RTT posé au centre de Tunis (RTT non applicables, politique congés § 3 et § 7)'
                          ELSE 'RTT posé par un non-cadre (RTT réservés aux grades G5-G8, politique congés § 3)' END
              FROM leave_requests r JOIN employees e USING (employee_id)
              JOIN job_positions p USING (position_id) JOIN sites s ON s.site_id = e.site_id
              WHERE r.leave_type_code = 'RTT' AND r.status = 'approved' AND (NOT {CADRE} OR {TUNIS})"""),
    # ------------------------------------------------------------------ leave balances
    Check("leave_balance_mismatch", "leave_balances", "consistency", "medium",
          "SELECT count(*) FROM leave_balances",
          """SELECT b.employee_id || '/' || b.year || '/' || b.leave_type_code, b.employee_id,
                    'taken_days différent de la somme des demandes approuvées de l''année (écart '
                    || abs(b.taken_days - coalesce(x.d, 0)) || ' j)'
             FROM leave_balances b
             LEFT JOIN LATERAL (SELECT sum(r.working_days) AS d FROM leave_requests r
                                WHERE r.employee_id = b.employee_id AND r.leave_type_code = b.leave_type_code
                                  AND r.status = 'approved' AND extract(year FROM r.start_date) = b.year) x ON true
             WHERE b.taken_days <> coalesce(x.d, 0)"""),
    Check("negative_leave_balance", "leave_balances", "validity", "high",
          "SELECT count(*) FROM leave_balances",
          """SELECT employee_id || '/' || year || '/' || leave_type_code, employee_id,
                    'solde R9 (acquis + report − pris) négatif ou compteur négatif'
             FROM leave_balances
             WHERE accrued_days < 0 OR taken_days < 0 OR carried_over_days < 0
                OR accrued_days + carried_over_days - taken_days < 0"""),
    Check("rtt_balance_policy_conflict", "leave_balances", "consistency", "medium",
          "SELECT count(*) FROM leave_balances WHERE leave_type_code = 'RTT'",
          f"""SELECT b.employee_id || '/' || b.year || '/RTT', b.employee_id,
                     CASE WHEN {TUNIS} THEN 'compteur RTT au centre de Tunis alors que la politique les exclut (§ 7)'
                          ELSE 'compteur RTT pour un non-cadre (politique congés § 3)' END
              FROM leave_balances b JOIN employees e USING (employee_id)
              JOIN job_positions p USING (position_id) JOIN sites s ON s.site_id = e.site_id
              WHERE b.leave_type_code = 'RTT' AND (NOT {CADRE} OR {TUNIS})"""),
    Check("missing_rtt_balance", "leave_balances", "completeness", "medium",
          f"""SELECT count(*) FROM employees e JOIN job_positions p USING (position_id) JOIN sites s ON s.site_id = e.site_id
              CROSS JOIN {YEARS} y(yr)
              WHERE {CADRE} AND NOT {TUNIS} AND e.hire_date <= least(make_date(y.yr, 12, 31), {REF})
                AND (e.termination_date IS NULL OR e.termination_date >= make_date(y.yr, 1, 1))""",
          f"""SELECT e.employee_id || '/' || y.yr || '/RTT', e.employee_id,
                     'cadre (G5-G8, France) employé en ' || y.yr || ' sans compteur RTT'
              FROM employees e JOIN job_positions p USING (position_id) JOIN sites s ON s.site_id = e.site_id
              CROSS JOIN {YEARS} y(yr)
              WHERE {CADRE} AND NOT {TUNIS} AND e.hire_date <= least(make_date(y.yr, 12, 31), {REF})
                AND (e.termination_date IS NULL OR e.termination_date >= make_date(y.yr, 1, 1))
                AND NOT EXISTS (SELECT 1 FROM leave_balances b WHERE b.employee_id = e.employee_id
                                AND b.leave_type_code = 'RTT' AND b.year = y.yr)"""),
    Check("missing_cp_balance", "leave_balances", "completeness", "medium",
          f"""SELECT count(*) FROM employees e CROSS JOIN {YEARS} y(yr)
              WHERE e.hire_date <= least(make_date(y.yr, 12, 31), {REF})
                AND (e.termination_date IS NULL OR e.termination_date >= make_date(y.yr, 1, 1))""",
          f"""SELECT e.employee_id || '/' || y.yr || '/CP', e.employee_id, 'salarié employé en ' || y.yr || ' sans compteur CP'
              FROM employees e CROSS JOIN {YEARS} y(yr)
              WHERE e.hire_date <= least(make_date(y.yr, 12, 31), {REF})
                AND (e.termination_date IS NULL OR e.termination_date >= make_date(y.yr, 1, 1))
                AND NOT EXISTS (SELECT 1 FROM leave_balances b WHERE b.employee_id = e.employee_id
                                AND b.leave_type_code = 'CP' AND b.year = y.yr)"""),
    # ------------------------------------------------------------------ employees
    Check("duplicate_employee", "employees", "uniqueness", "high",
          "SELECT count(*) FROM employees",
          """SELECT b.employee_id::text, b.employee_id, 'même code ou même e-mail que le salarié ' || a.employee_id
             FROM employees a JOIN employees b ON a.employee_id < b.employee_id
              AND (a.employee_code = b.employee_code OR lower(a.work_email) = lower(b.work_email))"""),
    Check("invalid_employment_dates", "employees", "validity", "high",
          "SELECT count(*) FROM employees",
          f"""SELECT employee_id::text, employee_id,
                     CASE WHEN termination_date < hire_date THEN 'départ avant embauche'
                          WHEN hire_date > {REF} THEN 'embauche après la date de référence'
                          WHEN birth_date > hire_date - INTERVAL '16 years' THEN 'moins de 16 ans à l''embauche'
                          ELSE 'plus de 70 ans à l''embauche' END
              FROM employees
              WHERE termination_date < hire_date OR hire_date > {REF}
                 OR birth_date > hire_date - INTERVAL '16 years' OR birth_date < hire_date - INTERVAL '70 years'"""),
    Check("inconsistent_employment_status", "employees", "consistency", "high",
          "SELECT count(*) FROM employees",
          f"""SELECT employee_id::text, employee_id,
                     CASE WHEN status = 'terminated' AND termination_date IS NULL THEN 'statut terminated sans date de départ'
                          WHEN status <> 'terminated' AND termination_date <= {REF} THEN 'date de départ passée mais statut ' || status
                          WHEN termination_reason IS NOT NULL AND termination_date IS NULL THEN 'motif de départ sans date'
                          ELSE 'statut terminated avec une date de départ future' END
              FROM employees
              WHERE (status = 'terminated' AND termination_date IS NULL)
                 OR (status <> 'terminated' AND termination_date <= {REF})
                 OR (termination_reason IS NOT NULL AND termination_date IS NULL)
                 OR (status = 'terminated' AND termination_date > {REF})"""),
    Check("on_leave_without_absence", "employees", "consistency", "low",
          "SELECT count(*) FROM employees WHERE status = 'on_leave'",
          f"""SELECT e.employee_id::text, e.employee_id, 'statut on_leave sans absence approuvée couvrant le ' || {REF}
              FROM employees e WHERE e.status = 'on_leave'
                AND NOT EXISTS (SELECT 1 FROM leave_requests r WHERE r.employee_id = e.employee_id
                                AND r.status = 'approved' AND {REF} BETWEEN r.start_date AND r.end_date)"""),
    Check("active_under_terminated_manager", "employees", "consistency", "medium",
          "SELECT count(*) FROM employees WHERE status <> 'terminated' AND manager_id IS NOT NULL",
          """SELECT e.employee_id::text, e.employee_id, 'manager ' || m.employee_id || ' parti'
             FROM employees e JOIN employees m ON m.employee_id = e.manager_id
             WHERE e.status <> 'terminated' AND m.status = 'terminated'"""),
    Check("inactive_department_head", "departments", "consistency", "medium",
          "SELECT count(*) FROM departments",
          """SELECT d.department_id::text, NULL::int,
                    CASE WHEN d.head_employee_id IS NULL THEN 'département sans responsable'
                         ELSE 'responsable ' || d.head_employee_id || ' absent ou parti' END
             FROM departments d LEFT JOIN employees e ON e.employee_id = d.head_employee_id
             WHERE d.head_employee_id IS NULL OR e.employee_id IS NULL OR e.status = 'terminated'"""),
    # ------------------------------------------------------------------ salaries
    Check("duplicate_salary_record", "salaries", "uniqueness", "high",
          "SELECT count(*) FROM salaries",
          """SELECT b.salary_id::text, b.employee_id, 'même date d''effet que la ligne ' || a.salary_id
             FROM salaries a JOIN salaries b ON a.employee_id = b.employee_id
              AND a.effective_date = b.effective_date AND a.salary_id < b.salary_id"""),
    Check("missing_salary", "employees", "completeness", "high",
          "SELECT count(*) FROM employees WHERE status <> 'terminated'",
          f"""SELECT e.employee_id::text, e.employee_id, 'salarié présent sans rémunération à la date de référence'
             FROM employees e WHERE e.status <> 'terminated'
               AND NOT EXISTS (SELECT 1 FROM salaries s WHERE s.employee_id = e.employee_id AND s.effective_date <= {REF})"""),
    Check("salary_dates_outside_employment", "salaries", "validity", "medium",
          "SELECT count(*) FROM salaries",
          """SELECT s.salary_id::text, s.employee_id,
                    CASE WHEN s.effective_date < e.hire_date THEN 'date d''effet avant embauche'
                         ELSE 'date d''effet après départ' END
             FROM salaries s JOIN employees e USING (employee_id)
             WHERE s.effective_date < e.hire_date OR s.effective_date > e.termination_date"""),
    # Current salary vs official range of the grade. R5: interns (Stage) and apprentices (Alternance) are paid
    # a stipend / a legal percentage, not on the grid → not examined. Above the max can be seniority → low.
    Check("salary_below_range", "salaries", "validity", "medium",
          f"""SELECT count(*) FROM employees e WHERE e.status <> 'terminated' AND e.contract_type IN ('CDI', 'CDD')
               AND EXISTS (SELECT 1 FROM salaries s WHERE s.employee_id = e.employee_id AND s.effective_date <= {REF})""",
          f"""SELECT s.salary_id::text, s.employee_id, 'salaire actuel sous le minimum de la grille du grade ' || p.grade
             FROM (SELECT DISTINCT ON (employee_id) * FROM salaries WHERE effective_date <= {REF}
                   ORDER BY employee_id, effective_date DESC, salary_id DESC) s
             JOIN employees e USING (employee_id) JOIN job_positions p USING (position_id)
             JOIN salary_grid g ON g.grade = p.grade
             WHERE e.status <> 'terminated' AND e.contract_type IN ('CDI', 'CDD') AND s.base_salary < g.min_salary"""),
    Check("salary_above_range", "salaries", "validity", "low",
          f"""SELECT count(*) FROM employees e WHERE e.status <> 'terminated' AND e.contract_type IN ('CDI', 'CDD')
               AND EXISTS (SELECT 1 FROM salaries s WHERE s.employee_id = e.employee_id AND s.effective_date <= {REF})""",
          f"""SELECT s.salary_id::text, s.employee_id, 'salaire actuel au-dessus du maximum de la grille du grade ' || p.grade
             FROM (SELECT DISTINCT ON (employee_id) * FROM salaries WHERE effective_date <= {REF}
                   ORDER BY employee_id, effective_date DESC, salary_id DESC) s
             JOIN employees e USING (employee_id) JOIN job_positions p USING (position_id)
             JOIN salary_grid g ON g.grade = p.grade
             WHERE e.status <> 'terminated' AND e.contract_type IN ('CDI', 'CDD') AND s.base_salary > g.max_salary"""),
    # ------------------------------------------------------------------ recruitment
    Check("duplicate_application", "applications", "uniqueness", "medium",
          "SELECT count(*) FROM applications",
          """SELECT b.application_id::text, NULL::int, 'même candidat et même offre que la candidature ' || a.application_id
             FROM applications a JOIN applications b ON a.candidate_ref = b.candidate_ref
              AND a.posting_id = b.posting_id AND a.application_id < b.application_id"""),
    Check("invalid_application_dates", "applications", "validity", "medium",
          "SELECT count(*) FROM applications",
          """SELECT a.application_id::text, NULL::int,
                    CASE WHEN a.last_update < a.applied_date THEN 'mise à jour avant la candidature'
                         WHEN a.applied_date < p.open_date THEN 'candidature avant l''ouverture de l''offre'
                         ELSE 'candidature après la clôture de l''offre' END
             FROM applications a JOIN job_postings p USING (posting_id)
             WHERE a.last_update < a.applied_date OR a.applied_date < p.open_date OR a.applied_date > p.close_date"""),
    Check("application_open_on_closed_posting", "applications", "consistency", "low",
          "SELECT count(*) FROM applications a JOIN job_postings p USING (posting_id) WHERE p.status IN ('filled', 'cancelled')",
          """SELECT a.application_id::text, NULL::int, 'candidature encore au stade ' || a.stage || ' sur une offre ' || p.status
             FROM applications a JOIN job_postings p USING (posting_id)
             WHERE p.status IN ('filled', 'cancelled') AND a.stage IN ('applied', 'screening', 'interview', 'offer')"""),
    # Multiple openings may be filled progressively. Count distinct candidates, not duplicate applications.
    Check("posting_hiring_inconsistent", "job_postings", "consistency", "medium",
          "SELECT count(*) FROM job_postings",
          f"""SELECT p.posting_id::text, NULL::int,
                     CASE WHEN p.close_date < p.open_date THEN 'clôture avant ouverture'
                          WHEN h.n > p.headcount THEN 'plus d''embauches (' || h.n || ') que de postes (' || p.headcount || ')'
                          WHEN p.status = 'filled' AND h.n < p.headcount THEN 'offre pourvue avec moins d''embauches que de postes'
                          WHEN p.status = 'cancelled' AND h.n > 0 THEN 'candidat embauché sur une offre ' || p.status
                          WHEN p.status = 'open' AND p.close_date IS NOT NULL THEN 'offre ouverte avec une date de clôture'
                          ELSE 'offre clôturée sans date de clôture' END
              FROM job_postings p
              CROSS JOIN LATERAL (SELECT count(DISTINCT a.candidate_ref) AS n FROM applications a
                                  WHERE a.posting_id = p.posting_id AND a.stage = 'hired') h
              WHERE p.close_date < p.open_date OR h.n > p.headcount OR (p.status = 'filled' AND h.n < p.headcount)
                 OR (p.status = 'cancelled' AND h.n > 0) OR (p.status = 'open' AND p.close_date IS NOT NULL)
                 OR (p.status IN ('filled', 'cancelled') AND p.close_date IS NULL)"""),
]


def run(conn: psycopg.Connection) -> tuple[list[dict], list[tuple]]:
    """Runs every check read-only; returns (one summary per check, the anomalies)."""
    summary, issues = [], []
    with conn.transaction():
        conn.execute("SET TRANSACTION READ ONLY")
        conn.execute("SET LOCAL search_path = public")
        for c in CHECKS:
            checked = conn.execute(c.checked_sql).fetchone()[0]
            rows = conn.execute(c.issues_sql).fetchall()
            summary.append({"check": c.name, "table": c.table, "dimension": c.dimension, "severity": c.severity,
                            "checked": checked, "failed": len(rows)})
            issues += [(c.table, str(rid), emp, c.name, c.dimension, c.severity, detail) for rid, emp, detail in rows]
    return summary, issues


def save(conn: psycopg.Connection, summary: list[dict], issues: list[tuple]) -> datetime:
    """One transaction: the new snapshot replaces the previous one (check_results keeps the history)."""
    run_id = datetime.now(timezone.utc)
    with conn.transaction():
        conn.execute("DELETE FROM dq.data_quality_issues")
        with conn.cursor() as cur:
            cur.executemany("""INSERT INTO dq.data_quality_issues (run_id, affected_table, record_id, employee_id,
                                   issue_type, dimension, severity, detail, detected_at)
                               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                            [(run_id, *i, run_id) for i in issues])
            cur.executemany("""INSERT INTO dq.check_results (run_id, check_name, affected_table, dimension, severity,
                                   checked, failed) VALUES (%s, %s, %s, %s, %s, %s, %s)""",
                            [(run_id, s["check"], s["table"], s["dimension"], s["severity"], s["checked"], s["failed"])
                             for s in summary])
    return run_id


def kpis(summary: list[dict]) -> dict:
    """Score per dimension = 1 − anomalies / records examined, over all checks of the dimension."""
    out = {}
    for dim in ("completeness", "consistency", "uniqueness", "validity"):
        rows = [s for s in summary if s["dimension"] == dim]
        checked, failed = sum(s["checked"] for s in rows), sum(s["failed"] for s in rows)
        out[dim] = round(1 - failed / checked, 4) if checked else None
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dry-run", action="store_true", help="print the counts, write nothing")
    a = ap.parse_args()
    with psycopg.connect(db_url("admin"), autocommit=True) as conn:
        summary, issues = run(conn)
        if not a.dry_run:
            run_id = save(conn, summary, issues)
    width = max(len(s["check"]) for s in summary)
    for s in sorted(summary, key=lambda s: (-s["failed"], s["check"])):
        print(f"{s['check']:<{width}}  {s['table']:<15} {s['dimension']:<12} {s['severity']:<6} "
              f"{s['failed']:>4} / {s['checked']}")
    print("KPI:", kpis(summary))
    print("by severity:", dict(Counter(i[5] for i in issues)))
    print("dry run, nothing written" if a.dry_run else f"{len(issues)} anomalies recorded in dq.data_quality_issues (run {run_id:%Y-%m-%d %H:%M:%S} UTC)")


if __name__ == "__main__":
    main()
