"""Data-quality caveat appended to an answer built from HRIS data (see data_quality.py).

When the records an answer used carry a known anomaly (overlapping leave, balance that does not add up,
RTT that contradicts the leave policy…), the assistant still gives the value AS RECORDED — nothing is
corrected — but says that it may be unreliable and points to HR. Only medium / high severity issues are
reported; the scope is the caller's (dq.caveats: own records, a manager's team except salaries, all for
hr_admin), so the note never reveals an anomaly about someone the user may not see. No figure in the note.
"""
from __future__ import annotations

import logging
import os

import sqlglot
from sqlglot import exp

from app.secure_sql import run_as_user
from nl2sql.validate import validate

ENABLED = os.getenv("DQ_CAVEATS", "1") != "0"

LABELS = {
    "duplicate_leave_request": ("demande de congé en double", "duplicate leave request"),
    "overlapping_leave_request": ("demandes de congé qui se chevauchent", "overlapping leave requests"),
    "invalid_leave_dates": ("dates de congé invalides", "invalid leave dates"),
    "leave_outside_employment": ("congé hors de la période d'emploi", "leave outside the employment period"),
    "rtt_request_not_entitled": ("RTT posés sans droit selon la politique congés", "RTT taken without entitlement under the leave policy"),
    "leave_balance_mismatch": ("compteur de congés différent des demandes approuvées", "leave counter differs from the approved requests"),
    "negative_leave_balance": ("solde de congés négatif", "negative leave balance"),
    "rtt_balance_policy_conflict": ("compteur RTT en contradiction avec la politique congés", "RTT counter contradicts the leave policy"),
    "missing_rtt_balance": ("compteur RTT manquant", "missing RTT counter"),
    "missing_cp_balance": ("compteur de congés payés manquant", "missing paid-leave counter"),
    "duplicate_employee": ("fiche salarié en double", "duplicate employee record"),
    "invalid_employment_dates": ("dates d'emploi invalides", "invalid employment dates"),
    "inconsistent_employment_status": ("statut d'emploi incohérent", "inconsistent employment status"),
    "active_under_terminated_manager": ("manager parti toujours rattaché", "manager who left still assigned"),
    "inactive_department_head": ("responsable de département absent", "department head missing"),
    "duplicate_salary_record": ("ligne de salaire en double", "duplicate salary record"),
    "missing_salary": ("salaire manquant", "missing salary"),
    "salary_dates_outside_employment": ("salaire daté hors de la période d'emploi", "salary dated outside employment"),
    "salary_below_range": ("salaire sous le minimum de la grille", "salary below its official range"),
    "duplicate_application": ("candidature en double", "duplicate application"),
    "invalid_application_dates": ("dates de candidature invalides", "invalid application dates"),
    "posting_hiring_inconsistent": ("offre d'emploi incohérente", "inconsistent job posting"),
}


# These are exactly the components of data_quality.py's record_id, in key order.
_KEYS = {
    "leave_balances": ("employee_id", "year", "leave_type_code"),
    "leave_requests": ("request_id",),
    "employees": ("employee_id",),
    "departments": ("department_id",),
    "salaries": ("salary_id",),
    "applications": ("application_id",),
    "job_postings": ("posting_id",),
}


def _record_keys(conn, user_id, role, tables, sql, rows):
    """Replay a row-preserving projection under the same restricted role, with internal keys added.

    Never send generated SQL to the privileged issue lookup. A grouped, distinct or derived
    result cannot be attributed safely by appending keys: skip the per-record warning there.
    """
    query = sqlglot.parse_one(sql, read="postgres")
    if (not isinstance(query, exp.Select) or not query.args.get("from_")
            or any(query.args.get(k) for k in ("with_", "distinct", "group", "having"))
            or query.find(exp.AggFunc, exp.Window)):
        return []
    sources = [query.args["from_"].this] + [j.this for j in query.args.get("joins") or []]
    parts = []
    width = 0
    for src in sources:
        if not isinstance(src, exp.Table):
            return []
        name = src.name.lower()
        if name not in tables:
            continue
        alias = src.args.get("alias") or src
        for col in _KEYS[name]:
            query = query.select(exp.column(col, table=alias.this.copy()).as_(f"_dq_{width}"), copy=False)
            width += 1
        parts.append((name, len(_KEYS[name])))
    if not parts:
        return []
    probe = validate(query.sql(dialect="postgres"))
    if not probe.ok:
        return []
    result = run_as_user(conn, user_id, role, probe.sql)
    if result.error or (rows is not None and [r[:-width] for r in result.rows] != rows):
        return []
    keys = set()
    for row in result.rows:
        values = row[-width:]
        for table, n in parts:
            key, values = values[:n], values[n:]
            if None not in key:  # nullable side of an outer join
                keys.add(table + ":" + "/".join(map(str, key)))
    return sorted(keys)


def caveat(conn, user_id: int, role: str, tables: list[str] | None, lang: str = "fr",
           *, sql: str | None = None, rows: list | None = None) -> str:
    """Return only supported warnings. Without a query, explicitly label the broader scope."""
    if not ENABLED or not tables:
        return ""
    relevant = sorted({t.lower().split(".")[-1] for t in tables} & _KEYS.keys())
    if not relevant:
        return ""
    try:
        keys = _record_keys(conn, user_id, role, relevant, sql, rows) if sql else None
        if keys == []:
            return ""
        flags = conn.execute(
            "SELECT issue_type, severity FROM dq.caveats(%s, %s, %s, %s) WHERE severity <> 'low'",
            (user_id, role, relevant, keys)).fetchall()
    except Exception as exc:
        # No raw SQL, error text, identities or data in monitoring logs.
        logging.getLogger(__name__).warning("DQ lookup skipped (%s)", type(exc).__name__)
        return ""
    if not flags:
        return ""
    if keys is None:
        return ("\n\n⚠️ Some accessible records carry warnings. The affected rows could not be matched "
                "to this result. Please check with the HR department." if lang == "en" else
                "\n\n⚠️ Certaines fiches accessibles présentent des anomalies. Leur lien avec ce résultat "
                "reste à vérifier auprès du service RH.")
    names = sorted({LABELS[t][lang == "en"] for t, _ in flags if t in LABELS})
    if not names:
        return ""
    high = any(severity == "high" for _, severity in flags)
    if lang == "en":
        return ("\n\n⚠️ Data quality warning (" + ", ".join(names) + "). "
                + ("A serious inconsistency affects this result. " if high else "")
                + "Values are shown as recorded. Please check with the HR department.")
    return ("\n\n⚠️ Anomalie dans les données (" + ", ".join(names) + "). "
            + ("Une incohérence importante affecte le résultat. " if high else "")
            + "Les valeurs affichées sont celles du système RH. Merci de vérifier auprès du service RH.")
