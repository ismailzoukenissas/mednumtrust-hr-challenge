-- =============================================================================
-- 01 — HRIS core tables (provided schema, names unchanged) + data
-- The challenge kit is mounted read-only at /seed/hris (see docker-compose.yml).
-- These tables live in schema "public" and are NOT readable by the chatbot roles:
-- the chatbot only sees the filtered views of schema "secure" (04_security.sql).
-- =============================================================================
\i /seed/hris/schema.sql

-- Load order respects foreign keys (same order as scripts/load_postgres.py).
-- employees.manager_id is self-referencing: FK checks run at end of statement, so one COPY is fine.
COPY sites                (site_id, name, city, country)                                    FROM '/seed/hris/csv/sites.csv'                WITH (FORMAT csv, HEADER true, NULL '');
COPY departments          (department_id, code, name, cost_center, head_employee_id)        FROM '/seed/hris/csv/departments.csv'          WITH (FORMAT csv, HEADER true, NULL '');
COPY job_positions        (position_id, title, job_family, grade, is_manager)               FROM '/seed/hris/csv/job_positions.csv'        WITH (FORMAT csv, HEADER true, NULL '');
COPY salary_grid          (grade, min_salary, max_salary, status_label)                     FROM '/seed/hris/csv/salary_grid.csv'          WITH (FORMAT csv, HEADER true, NULL '');
COPY employees            (employee_id, employee_code, first_name, last_name, work_email, gender, birth_date, hire_date,
                           termination_date, termination_reason, contract_type, department_id, position_id, manager_id,
                           site_id, work_mode, fte, status)                                 FROM '/seed/hris/csv/employees.csv'            WITH (FORMAT csv, HEADER true, NULL '');
COPY employee_private     (employee_id, national_id, iban, personal_email, phone, home_address, medical_notes)
                                                                                            FROM '/seed/hris/csv/employee_private.csv'     WITH (FORMAT csv, HEADER true, NULL '');
COPY salaries             (salary_id, employee_id, effective_date, base_salary, bonus_target_pct, change_reason)
                                                                                            FROM '/seed/hris/csv/salaries.csv'             WITH (FORMAT csv, HEADER true, NULL '');
COPY leave_types          (leave_type_code, label, paid)                                    FROM '/seed/hris/csv/leave_types.csv'          WITH (FORMAT csv, HEADER true, NULL '');
COPY leave_requests       (request_id, employee_id, leave_type_code, start_date, end_date, working_days, status,
                           approver_id, created_at)                                         FROM '/seed/hris/csv/leave_requests.csv'       WITH (FORMAT csv, HEADER true, NULL '');
COPY leave_balances       (employee_id, year, leave_type_code, accrued_days, taken_days, carried_over_days)
                                                                                            FROM '/seed/hris/csv/leave_balances.csv'       WITH (FORMAT csv, HEADER true, NULL '');
COPY trainings            (training_id, title, category, provider, duration_hours, cost_eur, mandatory)
                                                                                            FROM '/seed/hris/csv/trainings.csv'            WITH (FORMAT csv, HEADER true, NULL '');
COPY training_enrollments (enrollment_id, employee_id, training_id, session_date, status, score)
                                                                                            FROM '/seed/hris/csv/training_enrollments.csv' WITH (FORMAT csv, HEADER true, NULL '');
COPY performance_reviews  (review_id, employee_id, review_year, reviewer_id, rating, objectives_met_pct, comments)
                                                                                            FROM '/seed/hris/csv/performance_reviews.csv'  WITH (FORMAT csv, HEADER true, NULL '');
COPY job_postings         (posting_id, title, department_id, position_id, site_id, open_date, close_date, status, headcount)
                                                                                            FROM '/seed/hris/csv/job_postings.csv'         WITH (FORMAT csv, HEADER true, NULL '');
COPY applications         (application_id, posting_id, candidate_ref, source, stage, applied_date, last_update)
                                                                                            FROM '/seed/hris/csv/applications.csv'         WITH (FORMAT csv, HEADER true, NULL '');
COPY app_config           (config_key, config_value)                                        FROM '/seed/hris/csv/app_config.csv'           WITH (FORMAT csv, HEADER true, NULL '');

-- Helpful indexes for the generated queries (allowed: "you may add views, indexes, roles and tables").
CREATE INDEX IF NOT EXISTS ix_employees_manager    ON employees (manager_id);
CREATE INDEX IF NOT EXISTS ix_employees_dept       ON employees (department_id);
CREATE INDEX IF NOT EXISTS ix_salaries_emp_date    ON salaries (employee_id, effective_date);
CREATE INDEX IF NOT EXISTS ix_leave_req_emp        ON leave_requests (employee_id);
CREATE INDEX IF NOT EXISTS ix_enrollments_emp      ON training_enrollments (employee_id);
CREATE INDEX IF NOT EXISTS ix_reviews_emp          ON performance_reviews (employee_id);
