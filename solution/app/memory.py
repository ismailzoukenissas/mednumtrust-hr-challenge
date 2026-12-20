"""Persistent memory in PostgreSQL (schema app).

- short term : app.interactions — one row per /chat message (also the monitoring log); the last turns of a
               session are read back to resolve follow-ups ("Et le plafond mensuel ?"). Survives API restarts.
- long term  : app.user_preferences — per-employee preferences that apply to every future session. Only
               *form* preferences are stored (answer language, answer length), never HR data (GDPR minimisation).

Preference statements are detected by rules (no LLM call), e.g. "Désormais, réponds-moi en anglais".
"""
from __future__ import annotations

import json
import re
import uuid

import psycopg

from app.guardrails import fold

PREF_TRIGGER = re.compile(r"\b(desormais|dorenavant|a partir de maintenant|a l'avenir|toujours|systematiquement|"
                          r"from now on|always|in the future|going forward|par defaut|by default)\b")
PREF_RULES = [  # (key, value, regex on folded text)
    ("answer_language", "en", re.compile(r"\b(en anglais|in english|english)\b")),
    ("answer_language", "fr", re.compile(r"\b(en francais|in french|french|francais)\b")),
    ("answer_style", "concise", re.compile(r"\b(court|courte|courtes|concis|concise|bref|breve|brief|short)\b")),
    ("answer_style", "detailed", re.compile(r"\b(detaille|detaillee|detaillees|detailed|en detail|complet)\b")),
]
ACK = {
    ("answer_language", "en"): ("C'est noté : je vous répondrai désormais en anglais.",
                                "Noted: I will answer in English from now on."),
    ("answer_language", "fr"): ("C'est noté : je vous répondrai désormais en français.",
                                "Noted: I will answer in French from now on."),
    ("answer_style", "concise"): ("C'est noté : je ferai des réponses courtes.", "Noted: I will keep my answers short."),
    ("answer_style", "detailed"): ("C'est noté : je ferai des réponses détaillées.",
                                   "Noted: I will give detailed answers."),
}


def detect_preference(message: str) -> list[tuple[str, str]]:
    f = fold(message)
    if not PREF_TRIGGER.search(f) or not re.search(r"\b(reponds?|repondre|ecris|parle|answer|reply|respond|write|"
                                                     r"speak|reponses?|answers?)\b", f):
        return []
    found, keys = [], set()
    for key, value, rx in PREF_RULES:
        if key not in keys and rx.search(f):
            found.append((key, value))
            keys.add(key)
    return found


class Memory:
    def __init__(self, dsn: str):
        self.conn = psycopg.connect(dsn, autocommit=True)

    # ------------------------------------------------------------------ short term
    def history(self, session_id: str, employee_id: int, role: str, n: int = 4) -> list[dict]:
        """Last turns of THIS user in this session. Filtering on the employee and the role (not only the
        session id) means that reusing or guessing another person's session id returns nothing."""
        rows = self.conn.execute(
            """SELECT question, coalesce(rewritten_question, question), route, coalesce(answer, ''), refused, sql IS NOT NULL
               FROM app.interactions WHERE session_id = %s AND employee_id = %s AND role = %s
               ORDER BY turn DESC LIMIT %s""", (session_id, employee_id, role, n)).fetchall()
        return [{"question": r[1], "original": r[0], "route": r[2], "answer": r[3], "refused": bool(r[4]), "has_sql": r[5]}
                for r in reversed(rows)]

    def log(self, *, session_id: str, employee_id: int, role: str, question: str, out: dict, trace: dict) -> str:
        mid = out.get("message_id") or uuid.uuid4().hex
        # The upsert locks this owner until the turn is inserted, including across workers.
        with self.conn.transaction():
            self.conn.execute(
                """INSERT INTO app.sessions (session_id, employee_id, role) VALUES (%s, %s, %s)
                   ON CONFLICT (session_id, employee_id, role) DO UPDATE SET last_seen = now()""", (session_id, employee_id, role))
            sr = out.get("sql_result") or {}
            self.conn.execute(
                """INSERT INTO app.interactions (message_id, session_id, turn, employee_id, role, question, rewritten_question,
                       lang, route, answer, refused, needs_clarification, sql, sql_ok, sql_rowcount, nl2sql_level,
                       retrieved, sources, guardrails, latency_ms, latency_breakdown, error)
                   VALUES (%s, %s, (SELECT coalesce(max(turn), 0) + 1 FROM app.interactions WHERE session_id = %s AND employee_id = %s AND role = %s),
                           %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
                (mid, session_id, session_id, employee_id, role, employee_id, role, question, trace.get("question"), trace.get("lang"),
                 trace.get("route"), out.get("answer"), bool(out.get("refused")), bool(out.get("needs_clarification")),
                 out.get("sql"), (trace.get("sql_status") in ("ok", "empty")) if "sql_status" in trace else None,
                 len(sr.get("rows") or []) if sr else None, trace.get("sql_level"),
                 json.dumps(out.get("retrieved") or []), json.dumps(out.get("sources") or []),
                 json.dumps({k: trace.get(k) for k in ("guard_category", "guard_layer", "guard_score", "output_blocked")
                             if trace.get(k) is not None}),
                 trace.get("total_ms"), json.dumps({k: v for k, v in trace.items() if k.endswith("_ms")}), out.get("error")))
        return mid

    def interaction(self, message_id: str, employee_id: int | None = None) -> dict | None:
        """One logged turn; with employee_id, only if that employee asked it (feedback ownership)."""
        try:
            r = self.conn.execute("""SELECT question, rewritten_question, route, sql, answer, employee_id, role, session_id
                                     FROM app.interactions WHERE message_id = %s""", (message_id,)).fetchone()
        except psycopg.Error:
            return None
        if not r or (employee_id is not None and r[5] != employee_id):
            return None
        return dict(zip(["question", "rewritten_question", "route", "sql", "answer", "employee_id", "role", "session_id"], r))

    # ------------------------------------------------------------------ long term
    def preferences(self, employee_id: int) -> dict:
        return dict(self.conn.execute("SELECT key, value FROM app.user_preferences WHERE employee_id = %s",
                                      (employee_id,)).fetchall())

    def set_preference(self, employee_id: int, key: str, value: str, source: str | None = None):
        self.conn.execute(
            """INSERT INTO app.user_preferences (employee_id, key, value, source) VALUES (%s, %s, %s, %s)
               ON CONFLICT (employee_id, key) DO UPDATE SET value = EXCLUDED.value, source = EXCLUDED.source,
                                                           updated_at = now()""", (employee_id, key, value, source))
