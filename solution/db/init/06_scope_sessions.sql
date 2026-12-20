-- R4, R5 and R12. For the default question "my team", filter BEFORE counting.
-- Keep the hierarchy in a separate view, suppressing a residual group of 1-4.
CREATE OR REPLACE VIEW secure_internal.salary_population WITH (security_barrier) AS
SELECT e.employee_id, e.manager_id = secure.ctx_user_id() AS direct, s.base_salary
FROM public.employees e
JOIN secure_internal.scope sc USING (employee_id)
JOIN LATERAL (
    SELECT base_salary FROM public.salaries
    WHERE employee_id = e.employee_id AND effective_date <= DATE '2026-12-01'
    ORDER BY effective_date DESC, salary_id DESC LIMIT 1
) s ON true
WHERE secure.ctx_role() = 'manager' AND e.employee_id <> secure.ctx_user_id()
  AND e.termination_date IS NULL AND e.contract_type IN ('CDI','CDD');

CREATE OR REPLACE VIEW secure.team_salary_stats WITH (security_barrier) AS
SELECT count(*) AS n_employees, round(avg(base_salary)) AS avg_base_salary
FROM secure_internal.salary_population WHERE direct
HAVING count(*) >= 5;

CREATE OR REPLACE VIEW secure.hierarchy_salary_stats WITH (security_barrier) AS
SELECT count(*) AS n_employees, round(avg(base_salary)) AS avg_base_salary
FROM secure_internal.salary_population
HAVING count(*) >= 5 AND count(*) FILTER (WHERE NOT direct) NOT BETWEEN 1 AND 4;
GRANT SELECT ON secure.hierarchy_salary_stats TO chatbot_ro;

-- Older installations shared one metadata row and one turn counter for equal session IDs.
-- Preserve message UUIDs and repair metadata even when both users already have history.
DO $$
BEGIN
    IF EXISTS (SELECT 1 FROM pg_constraint WHERE conrelid='app.sessions'::regclass
               AND contype = 'p' AND cardinality(conkey)=1) THEN
        ALTER TABLE app.sessions DROP CONSTRAINT sessions_pkey,
            ADD PRIMARY KEY(session_id, employee_id, role);
        INSERT INTO app.sessions(session_id, employee_id, role, created_at, last_seen)
        SELECT session_id, employee_id, role, min(created_at), max(created_at)
        FROM app.interactions GROUP BY session_id, employee_id, role
        ON CONFLICT (session_id, employee_id, role) DO UPDATE SET last_seen=excluded.last_seen;
        WITH ordered AS (
            SELECT message_id, row_number() OVER (
                PARTITION BY session_id, employee_id, role ORDER BY turn, created_at, message_id
            ) AS n FROM app.interactions
        )
        UPDATE app.interactions i SET turn=o.n FROM ordered o
        WHERE i.message_id=o.message_id AND i.turn<>o.n;
    END IF;
END $$;
CREATE UNIQUE INDEX IF NOT EXISTS ix_owner_turn ON app.interactions(session_id,employee_id,role,turn);
