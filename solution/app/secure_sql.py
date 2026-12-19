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

from dataclasses import dataclass, field

import psycopg

ROLES = {"employee", "manager", "hr_admin"}
MAX_ROWS = 200


@dataclass
class SqlResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list] = field(default_factory=list)
    truncated: bool = False
    error: str | None = None


def _jsonable(v):
    if v is None or isinstance(v, (int, float, str, bool)):
        return v
    try:                       # Decimal, date, ...
        f = float(v)
        return int(f) if f.is_integer() and "." not in str(v) else f
    except (TypeError, ValueError):
        return str(v)


def run_as_user(conn: psycopg.Connection, employee_id: int, role: str, sql: str,
                max_rows: int = MAX_ROWS, timeout_ms: int = 5000) -> SqlResult:
    if role not in ROLES:
        return SqlResult(error="unknown role")
    employee_id = int(employee_id)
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
                                 truncated=len(rows) > max_rows)
    except psycopg.Error as e:
        msg = (e.diag.message_primary if getattr(e, "diag", None) and e.diag.message_primary else str(e))
        return SqlResult(error=msg.splitlines()[0][:300])
