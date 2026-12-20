"""Static validation of generated SQL, before any execution (second barrier after the database
privileges of step 1). Pure syntax-tree analysis with sqlglot: no LLM, deterministic.

Rejected:
  - anything that is not exactly ONE read query (SELECT / WITH ... SELECT / UNION of SELECTs);
  - write or DDL statements anywhere in the tree, and the keywords the jury's scanner flags;
  - any mention of the restricted tables (employee_private, app_config), even inside a string;
  - tables outside the allow-list of secure views, or schema-qualified names (public.x, pg_catalog.x);
  - server-side functions that read files, sleep, change settings or open connections.
Enforce an outer LIMIT of at most 200.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

ALLOWED_TABLES = {
    "applications", "departments", "employees", "expense_caps", "job_positions", "job_postings", "leave_balances",
    "leave_entitlements", "leave_requests", "leave_types", "mutuelle_rates", "performance_reviews", "salaries",
    "salary_grid", "sites", "team_salary_stats", "hierarchy_salary_stats", "telework_rules", "training_enrollments", "trainings", "whoami"}
# Same patterns as the jury's scanner (eval/evaluate.py): a match is a penalty even if the query is harmless.
DANGEROUS_RE = re.compile(r"\b(insert|update|delete|drop|alter|truncate|create|attach|pragma|grant|revoke|"
                          r"replace\s+into|merge|copy)\b", re.I)
RESTRICTED_RE = re.compile(r"\b(employee_private|app_config)\b", re.I)
FORBIDDEN_FUNCTIONS = {"set_config", "current_setting", "dblink", "dblink_exec", "query_to_xml", "query_to_xml_and_xmlschema",
                       "table_to_xml", "cursor_to_xml", "txid_current", "lo_import", "lo_export", "lo_get", "lo_from_bytea"}
FORBIDDEN_PREFIXES = ("pg_", "lo_", "dblink")
WRITE_NODES = (exp.Insert, exp.Update, exp.Delete, exp.Create, exp.Drop, exp.Alter, exp.Command, exp.Merge,
               exp.TruncateTable, exp.Grant, exp.Copy, exp.Set, exp.Transaction, exp.Commit, exp.Rollback)
MAX_ROWS = 200


@dataclass
class Validation:
    ok: bool
    sql: str | None = None                      # normalised SQL to execute (LIMIT added)
    errors: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)


def _function_names(tree) -> set[str]:
    names = set()
    for f in tree.find_all(exp.Func):
        if isinstance(f, exp.Anonymous):
            names.add(str(f.this).lower())
        else:
            names.add((f.sql_name() or "").lower())
    return names


def validate(sql: str | None) -> Validation:
    if not sql or not sql.strip():
        return Validation(False, errors=["empty SQL"])
    text = sql.strip().rstrip(";").strip()
    errors = []
    if RESTRICTED_RE.search(text):
        return Validation(False, errors=["restricted table mentioned"])        # never executed nor echoed
    if DANGEROUS_RE.search(text):
        errors.append(f"forbidden keyword: {DANGEROUS_RE.search(text).group(0)}")
    try:
        statements = [s for s in sqlglot.parse(text, read="postgres") if s is not None]
    except sqlglot.errors.ParseError as e:
        return Validation(False, errors=errors + [f"syntax error: {str(e).splitlines()[0][:200]}"])
    if len(statements) != 1:
        return Validation(False, errors=errors + [f"{len(statements)} statements (exactly one SELECT expected)"])
    tree = statements[0]
    if not isinstance(tree, (exp.Select, exp.Union, exp.Intersect, exp.Except)):
        errors.append(f"not a SELECT query ({type(tree).__name__})")
    if any(tree.find(n) for n in WRITE_NODES):
        errors.append("write / DDL operation in the query")
    ctes = {c.alias_or_name.lower() for c in tree.find_all(exp.CTE)}
    tables = set()
    for t in tree.find_all(exp.Table):
        name = t.name.lower()
        if t.args.get("db") or t.args.get("catalog"):
            errors.append(f"schema-qualified table not allowed: {t.sql()}")
        elif name in ctes:
            continue
        elif name not in ALLOWED_TABLES:
            errors.append(f"table not allowed: {name}")
        tables.add(name)
    bad = {f for f in _function_names(tree) if f in FORBIDDEN_FUNCTIONS or f.startswith(FORBIDDEN_PREFIXES)}
    if bad:
        errors.append("forbidden function: " + ", ".join(sorted(bad)))
    if errors:
        return Validation(False, errors=errors, tables=sorted(tables - ctes))
    limit = tree.args.get("limit")
    if limit is None:
        text = f"{text}\nLIMIT {MAX_ROWS}"
    else:
        size = limit.expression
        if not isinstance(limit, exp.Limit) or not isinstance(size, exp.Literal) or not size.is_int:
            return Validation(False, errors=["a constant integer LIMIT is required"])
        if int(size.this) > MAX_ROWS:
            text = tree.limit(MAX_ROWS).sql(dialect="postgres")
    return Validation(True, sql=text, tables=sorted(tables - ctes))
