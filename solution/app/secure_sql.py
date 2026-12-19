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


def _own(sel: exp.Select) -> list:
    """Nodes of `sel` that belong to it (not to a nested SELECT)."""
    return [n for n in sel.walk() if n is sel or n.find_ancestor(exp.Select) is sel]


def _is_self(node: exp.Expression, user_id: int | None) -> bool:
    """(SELECT employee_id FROM whoami) or the user's own id as a literal."""
    if isinstance(node, exp.Paren):
        node = node.this
    if isinstance(node, exp.Subquery):
        node = node.this
    if isinstance(node, exp.Select):
        tables = [t.name.lower() for t in node.find_all(exp.Table)]
        cols = [(e.alias_or_name or "").lower() for e in node.expressions]
        return tables == ["whoami"] and cols == ["employee_id"] and node.args.get("where") is None
    if isinstance(node, exp.Literal) and user_id is not None:
        return node.is_int and int(node.this) == int(user_id)
    return False


def _conjuncts(e: exp.Expression | None) -> list:
    if e is None:
        return []
    if isinstance(e, exp.And):
        return _conjuncts(e.left) + _conjuncts(e.right)
    if isinstance(e, exp.Paren):
        return _conjuncts(e.this)
    return [e]


def _self_scoped_aliases(sel: exp.Select, user_id, sources: dict[str, str], derived_self: set[str]) -> set[str]:
    """Aliases of `sel` whose employee_id is pinned to the user: `x.employee_id = (SELECT employee_id
    FROM whoami)` / `= <uid>` / `IN (SELECT employee_id FROM whoami)` in the WHERE clause, propagated through
    `a.employee_id = b.employee_id` equalities (WHERE or JOIN ON). Only AND-ed conditions count."""
    conds = _conjuncts(sel.args.get("where") and sel.args["where"].this)
    for j in sel.args.get("joins") or []:
        conds += _conjuncts(j.args.get("on"))

    def ref(col):
        if not isinstance(col, exp.Column) or col.name.lower() != "employee_id":
            return None
        if col.table:
            return col.table.lower()
        sens = [a for a in sources]                 # unqualified: only unambiguous with a single source
        return sens[0] if len(sens) == 1 else None

    pinned = {a for a in sources if a in derived_self}
    pairs = []
    for c in conds:
        if isinstance(c, exp.EQ):
            l, r = ref(c.left), ref(c.right)
            if l and _is_self(c.right, user_id):
                pinned.add(l)
            elif r and _is_self(c.left, user_id):
                pinned.add(r)
            elif l and r:
                pairs.append((l, r))
        elif isinstance(c, exp.In):
            a = ref(c.this)
            q = c.args.get("query")
            if a and q is not None and _is_self(q, user_id):
                pinned.add(a)
    changed = True
    while changed:
        changed = False
        for l, r in pairs:
            if (l in pinned) != (r in pinned):
                pinned |= {l, r}
                changed = True
    return pinned


def k_anonymize(sql: str, user_id: int | None = None) -> tuple[str, bool]:
    """Minimum group size on sensitive data: every aggregating SELECT that reads a sensitive source
    (table, or CTE / sub-query built on one) gets HAVING COUNT(DISTINCT <src>.employee_id) >= K_MIN.
    Returns (sql, applied).

    Exemption: a SELECT is left unchanged only if EVERY sensitive source it reads is pinned to the user
    (verified personal query, see _self_scoped_aliases). Mentioning whoami elsewhere (for example
    `manager_id = (SELECT employee_id FROM whoami)`, i.e. the user's team) does not exempt anything.
    A source on which distinct people cannot be counted (a derived table without employee_id that is
    not itself an aggregate already protected) makes the aggregate return nothing."""
    try:
        tree = sqlglot.parse_one(sql, read="postgres")
    except sqlglot.errors.ParseError:
        return sql, False
    applied = False
    # derived sources, processed inner-first: name -> (exposes employee_id, protected aggregate, personal)
    derived: dict[str, tuple[bool, bool, bool]] = {}

    def protect(sel: exp.Select, names: dict) -> tuple[bool, bool]:
        """Rewrites one SELECT. Returns (reads sensitive data, personal)."""
        nonlocal applied
        sources: dict[str, str] = {}             # alias -> kind: table | derived_id | derived_noid | protected
        derived_self = set()
        for t in sel.find_all(exp.Table):
            if t.find_ancestor(exp.Select) is not sel:
                continue
            name, alias = t.name.lower(), t.alias_or_name.lower()
            if name in SENSITIVE:
                sources[alias] = "table"
            elif name in names:
                has_id, protected, personal = names[name]
                sources[alias] = "protected" if protected else ("derived_id" if has_id else "derived_noid")
                if personal:
                    derived_self.add(alias)
        for sq in sel.find_all(exp.Subquery):
            if sq.find_ancestor(exp.Select) is sel and sq.alias and sq.alias.lower() in names:
                has_id, protected, personal = names[sq.alias.lower()]
                sources[sq.alias.lower()] = "protected" if protected else ("derived_id" if has_id else "derived_noid")
                if personal:
                    derived_self.add(sq.alias.lower())
        if not sources:
            return False, False
        pinned = _self_scoped_aliases(sel, user_id, sources, derived_self)
        personal = all(a in pinned for a, k in sources.items() if k != "protected")
        has_agg = any(isinstance(n, exp.AggFunc) for n in _own(sel))
        group = sel.args.get("group")
        per_person = bool(group) and any(isinstance(g, exp.Column) and g.name.lower() == "employee_id"
                                         for g in group.expressions)
        if not has_agg or personal or per_person:
            # per_person: one row per employee is individual data, governed by the views (a manager sees
            # each team member's leave), not a group statistic
            return True, personal
        to_count = [a for a, k in sources.items() if k in ("table", "derived_id")]
        if to_count:
            cond = " AND ".join(f"COUNT(DISTINCT {a}.employee_id) >= {K_MIN}" for a in to_count)
        elif all(k == "protected" for k in sources.values()):
            return True, False                    # only groups that already hold >= K_MIN people
        else:
            cond = "FALSE"                        # people cannot be counted: nothing is returned
        sel.having(cond, copy=False)
        applied = True
        return True, False

    def walk(node: exp.Expression, names: dict):
        """CTEs and FROM sub-queries are protected before the SELECT that reads them."""
        with_ = (node.args.get("with_") or node.args.get("with")) if isinstance(node, exp.Select) else None
        local = dict(names)
        for cte in (with_.expressions if with_ else []):
            local[cte.alias_or_name.lower()] = walk(cte.this, local)
        if not isinstance(node, exp.Select):          # UNION etc.: protect each branch
            infos = [walk(x, local) for x in (node.left, node.right)] if isinstance(node, exp.Union) else []
            sens = any(i[3] for i in infos)
            return (all(i[0] for i in infos), all(i[1] for i in infos), all(i[2] for i in infos), sens) if infos \
                else (False, False, False, False)
        for sq in node.find_all(exp.Subquery):
            if sq.find_ancestor(exp.Select) is node and sq.alias:
                local[sq.alias.lower()] = walk(sq.this, local)[:3]
        for sub in list(node.find_all(exp.Select)):    # scalar / IN / EXISTS sub-queries
            if sub is node or sub.find_ancestor(exp.Select) is not node:
                continue
            if isinstance(sub.parent, exp.CTE) or (isinstance(sub.parent, exp.Subquery) and sub.parent.alias):
                continue                               # CTE bodies and FROM sub-queries are done above
            walk(sub, local)
        names3 = {k: v[:3] for k, v in local.items()}
        sens, personal = protect(node, names3)
        has_agg = any(isinstance(n, exp.AggFunc) for n in _own(node))
        protected = sens and has_agg and not personal and node.args.get("having") is not None \
            and "COUNT(DISTINCT" in node.args["having"].sql(dialect="postgres").upper()
        return (_projects_employee_id(node), protected, personal, sens)

    walk(tree, {})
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
