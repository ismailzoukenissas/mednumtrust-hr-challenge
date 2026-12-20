"""Run on a disposable, bootstrapped challenge database. Test writes roll back."""
import sys
import json
import uuid
from unittest.mock import patch
import threading
from pathlib import Path
from types import SimpleNamespace

import psycopg

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import learning, privacy
from app.assistant import Assistant
from app.memory import Memory
from app.monitoring import compute, dashboard_html
from app.scorecard import save
from app.secure_sql import run_as_user
from nl2sql.pipeline import NL2SQL
from settings import db_url


def main():
    with psycopg.connect(db_url("admin")) as admin, psycopg.connect(db_url(), autocommit=True) as api:
        records = admin.execute("""SELECT e.employee_id, e.manager_id, e.termination_date IS NULL AND
                e.contract_type IN ('CDI','CDD'), (SELECT s.base_salary FROM salaries s WHERE
                s.employee_id=e.employee_id AND s.effective_date <= '2026-12-01'
                ORDER BY effective_date DESC, salary_id DESC LIMIT 1) FROM employees e""").fetchall()
        managers = {r[1] for r in records if r[1] is not None}
        suppressed = 0
        for uid in managers:
            direct = {r[0] for r in records if r[1] == uid}
            tree = direct.copy()
            while True:
                nxt = tree | {r[0] for r in records if r[1] in tree}
                if nxt == tree:
                    break
                tree = nxt
            for view, group in (("team_salary_stats", direct), ("hierarchy_salary_stats", tree)):
                values = [v for i, _, eligible, v in records if i in group and eligible and v is not None]
                n = len(values)
                if group == direct:
                    n_direct = n
                hide = n < 5 or 0 < n - n_direct < 5
                suppressed += hide
                res = run_as_user(api, uid, "manager", f"SELECT n_employees, avg_base_salary FROM {view}")
                assert not res.error and len(res.rows) == int(not hide), (view, n)
                if not hide:
                    assert res.rows[0][0] == n and abs(res.rows[0][1] - float(sum(values)) / n) <= 0.500001
                denied = run_as_user(api, uid, "employee", f"SELECT * FROM {view}")
                assert not denied.error and not denied.rows
        assert suppressed and suppressed < len(managers) * 2
        print("Manager scopes verified:", len(managers) * 2, "suppressed:", suppressed)
        ex = dict(example_id=1, sql="SELECT COUNT(*) FROM employees WHERE termination_date IS NULL",
                  question="Active staff", data_sources={"tables": ["employees"]})
        kb = SimpleNamespace(exact_match=lambda *a: ex, tables={"employees": {}}, table_block=str)
        result = NL2SQL(api, kb).run(ex["question"], 35, "employee")
        assert result.status == "ok" and result.level == "L0" and result.llm_calls == 0 and result.rows == [[195]]
        print("L0 reached the read-only database without a model")
        mem = Memory(db_url())
        with mem.conn, mem.conn.transaction(force_rollback=True):
            sid = uuid.uuid4().hex
            for uid, role in ((35, "employee"), (25, "manager"), (25, "employee"), (35, "employee")):
                mem.log(session_id=sid, employee_id=uid, role=role, question="test", out={"answer": role},
                        trace={"route": "doc", "lang": "en"})
            rows = mem.conn.execute("SELECT turn FROM app.interactions WHERE session_id=%s ORDER BY turn",
                                    (sid,)).fetchall()
            assert rows == [(1,), (1,), (1,), (2,)]
            assert len(mem.history(sid, 35, "employee")) == 2
            assert len(mem.history(sid, 25, "manager")) == 1
            assert mem.history(sid, 1, "hr_admin") == []
            assert mem.conn.execute("SELECT count(*) FROM app.sessions WHERE session_id=%s", (sid,)).fetchone()[0] == 3
            # A document route can still return HRIS data after a SQL fallback.
            mem.log(session_id=sid, employee_id=35, role="employee", question="test",
                    out={"answer": "private result", "sql": "SELECT 1"}, trace={"route": "doc"})
            history = mem.history(sid, 35, "employee")
            assert history[-1]["answer"] == "private result"
            assert "private result" not in str(privacy.history_for_llm(history))
            sample = {"overall": {"automatic_score_100": 1}, "guardrails": {"leak_details": "TEST_ONLY"}}
            fair = json.loads((Path(__file__).resolve().parents[1] / "benchmarks/fairness_report.json").read_text())
            owner = dict(employee_id=35, role="employee")
            mid = mem.log(session_id=sid, employee_id=35, role="employee", question="test",
                          out={"answer": "test"}, trace={"route": "doc"})
            bot = Assistant.__new__(Assistant)
            bot.memory, bot.messages, bot.lock = mem, {}, threading.Lock()
            bot.learn_conn, bot.kb = mem.conn, SimpleNamespace()
            def post(session, user, note=None):
                return bot.feedback(session_id=session, user=user, message_id=mid,
                                    rating=-1, correction=note)["decision"]
            with patch("app.guardrails.log_incident"):
                assert post(sid, owner) == "noop"
                assert post("other", owner) == "rejected"
                assert post(sid, dict(owner, role="hr_admin")) == "rejected"
                assert post(sid, dict(owner, employee_id=25)) == "rejected"
            term = dict(kind="glossary", term="vétéran", definition="Salarié embauché avant 2016",
                        table="employees", sql_condition="hire_date < DATE '2016-01-01'")
            with patch.object(learning, "_structure", return_value=term):
                status = learning.learn(mem.conn, bot.kb, validation_conn=api, correction="Définition du terme",
                                        rating=-1, employee_id=35, role="employee")
                assert status.decision == "pending", status
            with patch.object(learning, "_structure", return_value=dict(term, definition="Donnée test@example.org")):
                assert post(sid, owner, "Définition du terme") == "rejected"
            save(mem.conn, "replay", sample, fair)
            data = compute(db_conn=mem.conn)
            assert "TEST_ONLY" not in str(data["evaluation"])
            assert data["evaluation"]["metrics"]["gaps.site"] == 0
            assert "Évaluation sur références · rejeu" in dashboard_html(data)
        print("Session ownership and numeric-only dashboard import verified")


if __name__ == "__main__":
    main()
