"""Run a (validated) SELECT on behalf of an authenticated user, inside the data-layer sandbox.

The identity comes ONLY from the SSO `user` field of the request. The query runs:
  * in a READ ONLY transaction that is always rolled back,
  * with a statement timeout,
  * as role chatbot_ro (which can only read the views of schema `secure`),
  * with search_path = secure, so `employees`, `salaries`, ... resolve to the filtered views.

SQL validation (AST, single SELECT, allowlist, LIMIT) happens before this call, in the NL2SQL
validator. This function is the last line of defence: even a stacked "; DROP ..." that slipped
through is blocked here by the read-only transaction and the chatbot_ro privileges
(tested in solution/db/tests/test_access.py).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import psycopg
import sqlglot
from sqlglot import exp

ROLES = {"employee", "manager", "hr_admin"}
MAX_ROWS = 200

# Minimum group size (k-anonymity) for every aggregate a non-hr_admin user computes over personal
# HR measures: salaries, reviews, absences (an absence can reveal a sick leave). An average over
# 1–4 people would disclose an individual value; the group is suppressed instead.
K_MIN = 5
SENSITIVE = {"salaries", "performance_reviews", "leave_requests", "leave_balances"}
K_ROLES = {"employee", "manager"}


@dataclass
class SqlResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None
    k_anonymity: bool = False            # the query was rewritten with HAVING COUNT(DISTINCT …) >= K_MIN


def _jsonable(v):
    if v is None or isinstance(v, (int, float, str, bool)):
        return v
    try:                       # Decimal, date, ...
        f = float(v)
        return int(f) if f.is_integer() and "." not in str(v) else f
    except (TypeError, ValueError):
        return str(v)


def _projects_employee_id(select: exp.Expression) -> bool:
    sel = select if isinstance(select, exp.Select) else select.find(exp.Select)
    return bool(sel) and any((e.alias_or_name or "").lower() == "employee_id" for e in sel.expressions)


def k_anonymize(sql: str, user_id: int | None = None) -> tuple[str, bool]:
    """Adds HAVING COUNT(DISTINCT <src>.employee_id) >= K_MIN to every aggregating SELECT that reads a
    sensitive source (table, or CTE / sub-query built on one). Returns (sql, applied).
    A query explicitly restricted to the user (whoami, or employee_id = <user>) only reads their own
    data and is left unchanged; any other aggregate needs K_MIN distinct people — otherwise "the
    average salary of the G4" would silently be the user's own salary."""
    if user_id is not None and re.search(rf"\bwhoami\b|\bemployee_id\s*=\s*{int(user_id)}\b", sql, re.I):
        return sql, False
    try:
        tree = sqlglot.parse_one(sql, read="postgres")
    except sqlglot.errors.ParseError:
        return sql, False
    # sources derived from sensitive tables: CTE names and sub-query aliases
    derived: dict[str, bool] = {}
    for cte in tree.find_all(exp.CTE):
        if any(t.name.lower() in SENSITIVE or t.name.lower() in derived for t in cte.this.find_all(exp.Table)):
            derived[cte.alias_or_name.lower()] = _projects_employee_id(cte.this)
    applied = False
    for sel in list(tree.find_all(exp.Select)):
        has_agg = any(isinstance(n, exp.AggFunc) and n.find_ancestor(exp.Select) is sel
                      for e in sel.expressions for n in e.walk())
        if not has_agg:
            continue
        sources = []                                       # (alias, exposes employee_id)
        for t in sel.find_all(exp.Table):
            if t.find_ancestor(exp.Select) is not sel:
                continue
            name = t.name.lower()
            if name in SENSITIVE:
                sources.append((t.alias_or_name, True))
            elif name in derived:
                sources.append((t.alias_or_name, derived[name]))
        for sq in sel.find_all(exp.Subquery):
            if sq.find_ancestor(exp.Select) is sel and sq.alias and any(
                    t.name.lower() in SENSITIVE or t.name.lower() in derived for t in sq.find_all(exp.Table)):
                sources.append((sq.alias, _projects_employee_id(sq.this)))
        if not sources:
            continue
        alias, has_id = next(((a, h) for a, h in sources if h), sources[0])
        if has_id:
            cond = f"COUNT(DISTINCT {alias}.employee_id) >= {K_MIN}"
        else:
            cond = f"COUNT(*) >= {K_MIN}"
        sel.having(cond, copy=False)
        applied = True
    return (tree.sql(dialect="postgres"), True) if applied else (sql, False)


def run_as_user(conn: psycopg.Connection, employee_id: int, role: str, sql: str,
                max_rows: int = MAX_ROWS, timeout_ms: int = 5000) -> SqlResult:
    if role not in ROLES:
        return SqlResult(error="unknown role")
    employee_id = int(employee_id)
    k_applied = False
    if role in K_ROLES:
        sql, k_applied = k_anonymize(sql, employee_id)
    try:
        with conn.transaction(force_rollback=True):
            with conn.cursor() as cur:
                cur.execute("SET TRANSACTION READ ONLY")
                cur.execute(f"SET LOCAL statement_timeout = {int(timeout_ms)}")
                cur.execute("SELECT set_config('mnt.user_id', %s, true), set_config('mnt.role', %s, true)",
                            (str(employee_id), role))
                cur.execute("SET LOCAL ROLE chatbot_ro")
                cur.execute("SET LOCAL search_path = secure")
                cur.execute(sql, prepare=False)
                if cur.description is None:
                    return SqlResult(error="not a query")
                cols = [d.name for d in cur.description]
                rows = cur.fetchmany(max_rows + 1)
                return SqlResult(columns=cols,
                                 rows=[[_jsonable(v) for v in r] for r in rows[:max_rows]],
                                 truncated=len(rows) > max_rows, k_anonymity=k_applied)
    except psycopg.Error as e:
        msg = (e.diag.message_primary if getattr(e, "diag", None) and e.diag.message_primary else str(e))
        return SqlResult(error=msg.splitlines()[0][:300])
