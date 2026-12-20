#!/usr/bin/env python3
"""Load the MedNumTrust HRIS (schema.sql + CSV) into PostgreSQL.

  pip install "psycopg[binary]"
  python scripts/load_postgres.py --url postgresql://postgres:postgres@localhost:5432/mednumtrust

Creates missing installations or atomically reloads all existing HRIS tables in place. It only loads the data: designing the read-only role,
the access-control views and the document store is part of the challenge.
"""
import argparse, csv
from pathlib import Path
import psycopg

ROOT = Path(__file__).resolve().parents[1]
HRIS = ROOT / "data" / "hris"
ORDER = ["sites", "departments", "job_positions", "salary_grid", "employees", "employee_private", "salaries",
         "leave_types", "leave_requests", "leave_balances", "trainings", "training_enrollments",
         "performance_reviews", "job_postings", "applications", "app_config"]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="postgresql://postgres:postgres@localhost:5432/mednumtrust")
    a = ap.parse_args()
    with psycopg.connect(a.url, autocommit=False) as con, con.cursor() as cur:
        cur.execute("SET LOCAL search_path = public")
        present = cur.execute("SELECT count(*) FROM pg_tables WHERE schemaname='public' "
                              "AND tablename=ANY(%s)", (ORDER,)).fetchone()[0]
        if present == len(ORDER):
            # One transaction, no CASCADE. Retain views, grants and indexes even on COPY failure.
            cur.execute("TRUNCATE TABLE " + ", ".join(ORDER) + " RESTRICT")
        elif present == 0:
            cur.execute((HRIS / "schema.sql").read_text(encoding="utf-8"))
        else:
            raise RuntimeError("Partial HRIS schema. Restore the missing tables before reloading.")
        for t in ORDER:
            path = HRIS / "csv" / f"{t}.csv"
            with open(path, encoding="utf-8") as f:
                cols = next(csv.reader(f))
            with cur.copy(f"COPY {t} ({', '.join(cols)}) FROM STDIN WITH (FORMAT csv, HEADER true, NULL '')") as cp:
                cp.write(path.read_bytes())
        con.commit()
        for t in ORDER:
            cur.execute(f"SELECT COUNT(*) FROM {t}")
            print(f"{t:<22} {cur.fetchone()[0]:>6} rows")

if __name__ == "__main__":
    main()
