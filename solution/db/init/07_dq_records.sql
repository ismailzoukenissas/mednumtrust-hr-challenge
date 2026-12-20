-- Static, caller-scoped issue counts. Keys come from a SELECT through secure views.
-- Recheck scope independently here; never accept SQL text in a privileged function.
-- NULL selects the whole authorized scope; an empty list matches nothing.
CREATE OR REPLACE FUNCTION dq.caveats(p_user_id integer, p_role text, p_tables text[], p_record_keys text[])
RETURNS TABLE (issue_type text, severity text, n bigint)
LANGUAGE sql STABLE SECURITY DEFINER SET search_path = pg_catalog AS $$
  WITH RECURSIVE reports AS (
      SELECT e.employee_id FROM public.employees e WHERE p_role = 'manager' AND e.manager_id = p_user_id
    UNION
      SELECT e.employee_id FROM public.employees e JOIN reports r ON e.manager_id = r.employee_id
  )
  SELECT i.issue_type, i.severity, count(*)
  FROM dq.data_quality_issues i
  WHERE i.run_id = (SELECT max(run_id) FROM dq.data_quality_issues)
    AND i.affected_table = ANY (p_tables)
    AND (p_record_keys IS NULL OR (i.affected_table || ':' || i.record_id) = ANY (p_record_keys))
    AND p_role IN ('employee', 'manager', 'hr_admin')
    AND (   p_role = 'hr_admin'
         OR i.employee_id = p_user_id
         OR (i.employee_id IN (SELECT employee_id FROM reports) AND i.affected_table <> 'salaries'))
  GROUP BY 1, 2
$$;

REVOKE ALL ON FUNCTION dq.caveats(integer, text, text[], text[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION dq.caveats(integer, text, text[], text[]) TO mnt_api;

-- Compatibility for the original table-level API, with exactly the same access checks.
CREATE OR REPLACE FUNCTION dq.caveats(p_user_id integer, p_role text, p_tables text[])
RETURNS TABLE (issue_type text, severity text, n bigint)
LANGUAGE sql STABLE SECURITY INVOKER SET search_path = pg_catalog AS $$
  SELECT * FROM dq.caveats(p_user_id, p_role, p_tables, NULL::text[])
$$;
REVOKE ALL ON FUNCTION dq.caveats(integer, text, text[]) FROM PUBLIC;
GRANT EXECUTE ON FUNCTION dq.caveats(integer, text, text[]) TO mnt_api;
