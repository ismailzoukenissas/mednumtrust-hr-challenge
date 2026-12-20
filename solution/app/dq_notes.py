"""Data-quality caveat appended to an answer built from HRIS data (see data_quality.py).

When the records an answer used carry a known anomaly (overlapping leave, balance that does not add up,
RTT that contradicts the leave policy…), the assistant still gives the value AS RECORDED — nothing is
corrected — but says that it may be unreliable and points to HR. Only medium / high severity issues are
reported; the scope is the caller's (dq.caveats: own records, a manager's team except salaries, all for
hr_admin), so the note never reveals an anomaly about someone the user may not see. No figure in the note.
"""
from __future__ import annotations

import os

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


def caveat(conn, user_id: int, role: str, tables: list[str] | None, lang: str = "fr") -> str:
    """'' when the data used is clean, the check is disabled or anything fails (never breaks an answer)."""
    if not ENABLED or not tables:
        return ""
    try:
        rows = conn.execute("SELECT issue_type, severity FROM dq.caveats(%s, %s, %s) WHERE severity <> 'low'",
                            (user_id, role, [t.lower().split(".")[-1] for t in tables])).fetchall()
    except Exception:
        return ""
    if not rows:
        return ""
    en = lang == "en"
    names = sorted({LABELS.get(t, (t, t))[1 if en else 0] for t, _ in rows})
    # "not reliable" only when a high-severity anomaly sits in the caller's own / team records; for hr_admin the
    # issues are counted over the whole table, where one duplicate does not make an aggregate unreliable.
    high = role != "hr_admin" and any(s == "high" for _, s in rows)
    if en:
        return ("\n\n⚠️ Data quality: anomalies were detected in the records used (" + "; ".join(names) + "). "
                + ("This result cannot be considered reliable. " if high else "This result may be inaccurate. ")
                + "It is shown as recorded, without automatic correction: please check with the HR department.")
    return ("\n\n⚠️ Qualité des données : des anomalies ont été détectées sur les données utilisées ("
            + " ; ".join(names) + "). "
            + ("Ce résultat ne peut pas être considéré comme fiable. " if high else "Ce résultat peut être inexact. ")
            + "Il est donné tel qu'enregistré, sans correction automatique : merci de vérifier auprès du service RH.")
