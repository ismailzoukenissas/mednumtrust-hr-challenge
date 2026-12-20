-- Data quality of the HRIS (data_quality.py). The HRIS tables of schema "public" are never modified:
-- anomalies are DETECTED and RECORDED here, never corrected automatically.
-- Idempotent: also applied to an existing database by bootstrap.py (migrations >= 04).
--
-- Who sees what:
--   dq.data_quality_issues  record level (affected table, record id, employee): owner only, like public.*
--                           (an issue type alone can reveal a confidential fact, e.g. "salary above range").
--   dq.check_results        one row per check and run: counts only → mnt_api (dashboard KPIs).
--   dq.caveats(...)         counts per issue type for the records the CALLER may see → mnt_api
--                           (the assistant warns the user that the data it used is inconsistent).
-- The chatbot role (chatbot_ro) has no access to schema dq at all.
CREATE SCHEMA IF NOT EXISTS dq;

CREATE TABLE IF NOT EXISTS dq.data_quality_issues (
    issue_id        BIGSERIAL PRIMARY KEY,
    run_id          TIMESTAMPTZ NOT NULL,                 -- = detection date of the run
    affected_table  TEXT NOT NULL,                        -- HRIS table holding the record
    record_id       TEXT NOT NULL,                        -- primary key; composite keys joined with '/'
    employee_id     INTEGER,                              -- employee concerned (scoping), NULL if none
    issue_type      TEXT NOT NULL,
    dimension       TEXT NOT NULL CHECK (dimension IN ('completeness', 'consistency', 'uniqueness', 'validity')),
    severity        TEXT NOT NULL CHECK (severity IN ('high', 'medium', 'low')),
    detail          TEXT,                                 -- ids and rule only: never a salary, name or private field
    detected_at     TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS dq_issues_emp ON dq.data_quality_issues (employee_id, affected_table);
CREATE INDEX IF NOT EXISTS dq_issues_run ON dq.data_quality_issues (run_id);

CREATE TABLE IF NOT EXISTS dq.check_results (
    run_id          TIMESTAMPTZ NOT NULL,
    check_name      TEXT NOT NULL,
    affected_table  TEXT NOT NULL,
    dimension       TEXT NOT NULL,
    severity        TEXT NOT NULL,
    checked         INTEGER NOT NULL,                     -- records examined (KPI denominator)
    failed          INTEGER NOT NULL,                     -- records with this issue
    PRIMARY KEY (run_id, check_name)
);

-- Latest run only (a run replaces the previous snapshot of issues, check_results keeps the history).
CREATE OR REPLACE VIEW dq.latest_checks AS
SELECT * FROM dq.check_results WHERE run_id = (SELECT max(run_id) FROM dq.check_results);

-- Issues of the records the caller may see, aggregated (no record id leaves this function):
--   employee: own records; manager: own + reports' records, except their salaries;
--   hr_admin: all. Same scope as secure_internal.scope / the secure views.
CREATE OR REPLACE FUNCTION dq.caveats(p_user_id integer, p_role text, p_tables text[])
RETURNS TABLE (issue_type text, severity text, n bigint)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog, public, dq AS $$
  WITH RECURSIVE reports AS (
      SELECT e.employee_id FROM public.employees e WHERE p_role = 'manager' AND e.manager_id = p_user_id
    UNION
      SELECT e.employee_id FROM public.employees e JOIN reports r ON e.manager_id = r.employee_id
  )
  SELECT i.issue_type, i.severity, count(*)
  FROM dq.data_quality_issues i
  WHERE i.run_id = (SELECT max(run_id) FROM dq.data_quality_issues)
    AND i.affected_table = ANY (p_tables)
    AND p_role IN ('employee', 'manager', 'hr_admin')
    AND (   p_role = 'hr_admin'
         OR i.employee_id = p_user_id
         OR (i.employee_id IN (SELECT employee_id FROM reports) AND i.affected_table <> 'salaries'))
  GROUP BY 1, 2
$$;

REVOKE ALL ON SCHEMA dq FROM PUBLIC;
REVOKE ALL ON ALL TABLES IN SCHEMA dq FROM PUBLIC;
REVOKE ALL ON FUNCTION dq.caveats(integer, text, text[]) FROM PUBLIC;
GRANT USAGE ON SCHEMA dq TO mnt_api;
GRANT SELECT ON dq.check_results, dq.latest_checks TO mnt_api;
GRANT EXECUTE ON FUNCTION dq.caveats(integer, text, text[]) TO mnt_api;
