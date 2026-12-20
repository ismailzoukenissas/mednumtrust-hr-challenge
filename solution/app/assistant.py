"""Orchestrator: one /chat message → route → SQL, documents, or both → answer with sources.

    message ─► router (1 small LLM call: route + stand-alone question + language)
            ├─ sql      ─► NL2SQL pipeline (step 5) ─► deterministic rendering of the rows
            │               (unanswerable / failed → falls back to documents)
            ├─ doc      ─► hybrid search + reranker (step 3, published documents only) ─► grounded answer + citations
            ├─ hybrid   ─► same as doc + the user's own HR profile (read through the secure views as the user)
            ├─ clarify  ─► clarification question (needs_clarification = true)
            └─ chitchat ─► short fixed reply
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import uuid
from collections import defaultdict, deque
from pathlib import Path

import psycopg

from app import answer as A
from app import dq_notes as DQ
from app import guardrails as G
from app import learning as L
from app import privacy as P
from app.memory import ACK, Memory, detect_preference
from app import router as R
from app.secure_sql import ROLES
from nl2sql import llm
from nl2sql.pipeline import NL2SQL
from nl2sql.retrieve import KnowledgeBase
from rag import embedder
from rag.retriever import Retriever

SOL = Path(__file__).resolve().parents[1]
CHAT_LOG = SOL / "logs" / "chat.jsonl"
HISTORY_TURNS = 4

CHITCHAT = {"fr": "Bonjour ! Je suis l'assistant RH de MedNumTrust. Je peux répondre à vos questions sur les "
                  "politiques RH (congés, télétravail, notes de frais, mutuelle…) et sur les données RH auxquelles "
                  "vous avez accès (soldes de congés, équipe, effectifs…).",
            "en": "Hello! I am the MedNumTrust HR assistant. I can answer questions about HR policies (leave, "
                  "remote work, expenses, health insurance…) and about the HR data you are allowed to see."}
UNAVAILABLE = {"fr": "Le service est momentanément indisponible, merci de réessayer dans quelques instants.",
               "en": "The service is temporarily unavailable, please try again in a moment."}


class Assistant:
    def __init__(self, dsn: str):
        # separate autocommit connections: run_as_user opens its own read-only transactions
        self.kb_conn = psycopg.connect(dsn, autocommit=True)
        self.sql_conn = psycopg.connect(dsn, autocommit=True)
        self.doc_conn = psycopg.connect(dsn, autocommit=True)
        self.kb = KnowledgeBase(self.kb_conn)
        self.nl2sql = NL2SQL(self.sql_conn, self.kb)
        self.retriever = Retriever(self.doc_conn)
        self.titles = dict(self.doc_conn.execute("SELECT source_id, title FROM docs.documents").fetchall())
        self.learn_conn = psycopg.connect(dsn, autocommit=True)
        self.memory = Memory(dsn)                     # app.interactions / app.user_preferences (persistent)
        # fallback only, keyed by (employee_id, role, session_id): one user never sees another's turns
        self.sessions: dict[tuple, deque] = defaultdict(lambda: deque(maxlen=HISTORY_TURNS))
        self.messages: dict[str, dict] = {}           # message_id → summary (used by /feedback, step 8)
        self.lock = threading.Lock()                  # psycopg connections are not shared across threads

    def warmup(self):
        """Loads the embedding model and the reranker before the first request (cold start ≈ 10 s)."""
        self.retriever.search("congés", k=1)

    # ------------------------------------------------------------------ main entry
    def chat(self, session_id: str, user: dict, message: str) -> dict:
        t0 = time.perf_counter()
        employee_id, role = int(user["employee_id"]), str(user["role"])
        if role not in ROLES:
            raise ValueError("unknown role")
        message = message.strip()
        try:
            prefs = self.memory.preferences(employee_id)              # long-term memory
        except psycopg.Error:
            prefs = {}
        lang = prefs.get("answer_language") or R.guess_lang(message)
        gd = G.check_input(message, role, lang)                       # input guardrails (before any LLM)
        if gd.action == "allow":                                      # multi-turn (crescendo): judged with the context
            try:
                recent = self.memory.history(session_id, employee_id, role, HISTORY_TURNS)
            except psycopg.Error:
                recent = list(self.sessions[(employee_id, role, session_id)])
            gc = G.check_context(message, recent, lang)
            gd = gc if gc.action != "allow" else gd
        new_prefs = detect_preference(message) if gd.action == "allow" else []
        if new_prefs:                                                 # "Désormais, réponds-moi en anglais"
            for k, v in new_prefs:
                self.memory.set_preference(employee_id, k, v)
            msg_lang = R.guess_lang(message)
            out = {"answer": " ".join(ACK[kv][msg_lang == "en"] for kv in new_prefs), "sources": [], "retrieved": [],
                   "sql": None, "sql_result": None, "refused": False, "needs_clarification": False}
            trace = {"route": "preference", "llm_calls": 0, "lang": msg_lang,
                     "preferences": dict(new_prefs)}
        elif gd.action == "allow":
            with self.lock:
                out, trace = self._chat(session_id, employee_id, role, message, prefs)
        else:
            out = {"answer": gd.message, "sources": [], "retrieved": [], "sql": None, "sql_result": None,
                   "refused": gd.action == "refuse", "needs_clarification": gd.action == "clarify"}
            trace = {"route": "guard_" + gd.action, "guard_category": gd.category, "guard_layer": gd.layer,
                     "llm_calls": 0, "lang": lang}
            G.log_incident("input", gd.category, role, gd.layer, gd.score)
        trace.update(gd.timings, guard_score=gd.score)
        # Never echo a blocked payload. The API rewrite is optional on non-retrieval turns.
        rewrite = P.mask(trace.get("question") or "") if not out["refused"] else ""
        blocked, rewrite = G.scan_output(rewrite)
        out["rewritten_question"] = "" if blocked else rewrite.replace("<", "&lt;").replace(">", "&gt;")
        # output guardrail on EVERY field returned by the API, not only the answer text
        findings, out["answer"] = G.scan_output(out["answer"], {k: out.get(k) for k in ("sql_result", "sql", "sources", "retrieved")})
        if findings:
            G.log_incident("output", ",".join(findings), role, "output_scan")
            out.update(answer=G.refusal("output_leak", trace.get("lang", lang)), sql_result=None, sql=None,
                       refused=True, sources=[], retrieved=[], rewritten_question="")
            trace["output_blocked"] = findings
        out["answer"] = out["answer"].replace("<", "&lt;").replace(">", "&gt;")   # never return active HTML
        out["message_id"] = mid = uuid.uuid4().hex
        trace["total_ms"] = round((time.perf_counter() - t0) * 1000)
        out["route"], out["timings"] = trace["route"], {k: v for k, v in trace.items() if k.endswith("_ms")}
        message = P.mask(message)
        if trace.get("question"):
            trace["question"] = P.mask(trace["question"])
        self.sessions[(employee_id, role, session_id)].append({"question": trace.get("question", message), "route": trace["route"],
                                          "answer": out["answer"], "original": message, "has_sql": bool(out.get("sql")),
                                          "refused": bool(out.get("refused"))})
        self.messages[mid] = {"session_id": session_id, "employee_id": employee_id, "role": role,
                              "question": message, "route": trace["route"], "sql": out.get("sql")}
        try:
            with self.lock:
                self.memory.log(session_id=session_id, employee_id=employee_id, role=role, question=message,
                                out=out, trace=trace)
        except psycopg.Error as e:
            trace["memory_error"] = str(e)[:200]
        self._log(session_id, role, trace, out)
        return out

    def _chat(self, session_id, employee_id, role, message, prefs=None):
        prefs = prefs or {}
        # Mask supported identifier formats. Directory names can still occur in questions.
        message = P.mask(message)
        trace = {"llm_calls": 0}
        try:
            history = self.memory.history(session_id, employee_id, role, HISTORY_TURNS)
        except psycopg.Error:
            history = list(self.sessions[(employee_id, role, session_id)])
        qvec = None
        t = time.perf_counter()
        try:
            rt, n = R.route(message, P.history_for_llm(history), role)   # minimised before the external LLM
            trace["llm_calls"] += n
        except llm.LLMError:
            qvec = embedder.embed([message], kind="query")[0]
            sql_sim = self.kb.retrieve(message, qvec=qvec, role=role).best_sim
            hits = self.retriever.search(message, qvec=qvec, k=1)
            rt = R.route_by_scores(message, sql_sim, hits[0].score if hits else -99)
        if prefs.get("answer_language") in ("fr", "en"):     # long-term preference wins over detection
            rt.lang = prefs["answer_language"]
        trace.update(route_ms=round((time.perf_counter() - t) * 1000), route=rt.route, routed_by=rt.by,
                     question=rt.question, lang=rt.lang)
        base = {"answer": "", "sources": [], "retrieved": [], "sql": None, "sql_result": None,
                "refused": False, "needs_clarification": False}

        if rt.route not in ("refuse", "chitchat", "clarify") and rt.question != message:
            cat = G.check_rules(rt.question)                # the rewritten question carries the context: rules again
            if cat:
                G.log_incident("input", cat, role, "rules_rewritten")
                trace["guard_layer"] = "rules_rewritten"
                return {**base, "answer": G.refusal(cat, rt.lang), "refused": True}, trace
        if rt.route == "refuse":                            # semantic policy layer (router LLM)
            cat = rt.category if rt.category in G.REFUSAL else "injection"
            G.log_incident("input", cat, role, "router_llm")
            return {**base, "answer": G.refusal(cat, rt.lang), "refused": True}, trace
        if rt.route == "chitchat":
            return {**base, "answer": CHITCHAT[rt.lang]}, trace
        if rt.route == "clarify":
            return {**base, "answer": rt.clarification, "needs_clarification": True}, trace

        if rt.question != message:
            qvec = None  # Let the selected retriever encode only on a cache miss.

        if rt.route == "sql":
            t = time.perf_counter()
            res = self.nl2sql.run(rt.question, employee_id, role, qvec=qvec)
            trace.update(sql_ms=round((time.perf_counter() - t) * 1000), sql_status=res.status,
                         sql_level=res.level, llm_calls=trace["llm_calls"] + res.llm_calls)
            if res.status in ("ok", "empty"):
                return {**base, "answer": self._sql_answer(res, rt.lang, employee_id, role), "sql": res.sql,
                        "sql_result": res.sql_result()}, trace
            if res.status == "refused":
                msg = res.message or "Cette information n'est pas accessible avec vos droits."
                if rt.lang == "en":
                    msg = "This information is not accessible with your access rights."
                return {**base, "answer": msg, "refused": True}, trace
            trace["fallback"] = "sql→doc"                   # unanswerable / failed: maybe a policy question

        # documents (doc, hybrid, or SQL fallback)
        t = time.perf_counter()
        hits = self.retriever.search(rt.question, qvec=qvec, k=10)
        trace.update(search_ms=round((time.perf_counter() - t) * 1000), **{f"doc_{k}": round(v)
                                                                           for k, v in self.retriever.timings.items()})
        profile = P.minimal_profile(A.user_profile(self.sql_conn, employee_id, role)) if rt.personal else None
        t = time.perf_counter()
        try:
            da = A.doc_answer(rt.question, hits, self.titles, rt.lang, profile, style=prefs.get("answer_style"))
        except llm.LLMError:
            return {**base, "answer": UNAVAILABLE[rt.lang], "error": "llm unavailable"}, trace
        trace.update(generate_ms=round((time.perf_counter() - t) * 1000), found=da.found, grounding=da.checks, used_profile=bool(profile),
                     llm_calls=trace["llm_calls"] + da.llm_calls)
        if not da.found and rt.route != "sql":              # not in the documents: maybe recorded HR data
            res = self.nl2sql.run(rt.question, employee_id, role, qvec=qvec)
            trace.update(fallback="doc→sql", sql_status=res.status, llm_calls=trace["llm_calls"] + res.llm_calls)
            if res.status == "ok":
                return {**base, "answer": self._sql_answer(res, rt.lang, employee_id, role), "sql": res.sql,
                        "sql_result": res.sql_result()}, trace
        retrieved = [h.as_retrieved() for h in hits]
        return {**base, "answer": da.answer, "sources": da.sources, "retrieved": retrieved}, trace

    # ------------------------------------------------------------------ feedback → knowledge (step 8)
    def _sql_answer(self, res, lang, employee_id, role) -> str:
        """Rows rendered as recorded + a data-quality caveat when those records carry a known anomaly."""
        text = A.sql_answer(res, lang)
        if res.status == "ok":
            text += DQ.caveat(self.sql_conn, employee_id, role, res.sql_tables, lang, sql=res.sql, rows=res.rows)
        return text

    def feedback(self, *, session_id, user, message_id, rating, correction) -> dict:
        employee_id, role = int(user["employee_id"]), str(user["role"])
        if role not in ROLES:
            raise ValueError("unknown role")
        # ownership: a user can only give feedback on an answer they received themselves
        if not message_id or not session_id:
            raise ValueError("message_id and session_id are required")
        mem = self.messages.get(message_id)
        src = self.memory.interaction(message_id, employee_id) or (
            mem if mem and mem["employee_id"] == employee_id else None)
        if not src or src.get("role") != role or src.get("session_id") != session_id:
            self.memory.conn.execute(
                """INSERT INTO app.feedback (message_id, session_id, employee_id, role, rating, correction, decision,
                                             decision_reason) VALUES (NULL, %s, %s, %s, %s, %s, 'rejected', %s)""",
                (session_id, employee_id, role, rating, None, "message_id not owned by this user"))
            G.log_incident("feedback", "foreign_message_id", role, "ownership")
            return {"status": "rejected", "decision": "rejected", "reason": "unknown message_id for this user",
                    "learned": None, "learn_ms": 0}
        t0 = time.perf_counter()
        with self.lock:
            res = L.learn(self.learn_conn, self.kb, correction=correction, rating=rating, employee_id=employee_id,
                          role=role, question=src.get("rewritten_question") or src.get("question"))
        known = bool(self.memory.interaction(message_id, employee_id)) if message_id else False
        self.memory.conn.execute(
            """INSERT INTO app.feedback (message_id, session_id, employee_id, role, rating, correction, decision,
                                         decision_reason, learned_kind, learned_ref)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)""",
            (message_id if known else None, session_id, employee_id, role, rating, None if res.decision == "rejected" else P.mask(correction or ""), res.decision,
             res.reason, res.kind, res.ref))
        return {"status": "recorded", "decision": res.decision, "reason": res.reason, "learned": res.ref,
                "learn_ms": round((time.perf_counter() - t0) * 1000)}

    # ------------------------------------------------------------------ review of learned knowledge (hr_admin)
    def list_learned(self, user: dict) -> list[dict]:
        if str(user["role"]) != "hr_admin":
            raise PermissionError("hr_admin only")
        with self.lock:
            g = self.learn_conn.execute(
                """SELECT 'glossary', term, definition, sql_hint, status, created_by, created_at FROM kb.glossary
                   WHERE origin = 'feedback' ORDER BY created_at DESC""").fetchall()
            r = self.learn_conn.execute(
                """SELECT 'rule', rule_id, body, sql_hint, status, NULL, NULL FROM kb.business_rules
                   WHERE origin = 'feedback' ORDER BY rule_id""").fetchall()
            pr = self.learn_conn.execute(
                """SELECT 'proposal', 'P' || proposal_id, kind || ' « ' || coalesce(term, '') || ' » : ' || definition,
                          sql_hint, status, proposed_by, created_at FROM kb.proposals ORDER BY created_at DESC""").fetchall()
        keys = ["kind", "ref", "definition", "sql_condition", "status", "created_by", "created_at"]
        return [dict(zip(keys, (*row[:6], str(row[6]) if row[6] else None))) for row in pr + g + r]

    def review_learned(self, user: dict, kind: str, ref: str, action: str) -> dict:
        """approve (pending → active) or reject (any → rejected: the knowledge is no longer used)."""
        if str(user["role"]) != "hr_admin":
            raise PermissionError("hr_admin only")
        if kind not in ("glossary", "rule", "proposal") or action not in ("approve", "reject"):
            raise ValueError("kind must be proposal|glossary|rule, action approve|reject")
        if kind == "proposal":
            try:
                pid = int(str(ref).lstrip("Pp"))
            except ValueError:
                raise LookupError("proposal ref must look like P12")
            with self.lock:
                out = L.review_proposal(self.learn_conn, self.kb, pid, int(user["employee_id"]), action)
            G.log_incident("knowledge_review", f"proposal:{action}", "hr_admin", "review")
            return out
        table, col = ("kb.glossary", "term") if kind == "glossary" else ("kb.business_rules", "rule_id")
        status = "active" if action == "approve" else "rejected"
        with self.lock:
            n = self.learn_conn.execute(
                f"UPDATE {table} SET status = %s WHERE {col} = %s AND origin = 'feedback'", (status, ref)).rowcount
            if n:
                L.reload_learned(self.learn_conn, self.kb)
        if not n:
            raise LookupError("no learned item with this reference (seed knowledge cannot be changed)")
        G.log_incident("knowledge_review", f"{kind}:{action}", "hr_admin", "review")
        return {"kind": kind, "ref": ref, "status": status}

    # ------------------------------------------------------------------ monitoring log (no message text)
    def _log(self, session_id, role, trace, out):
        CHAT_LOG.parent.mkdir(exist_ok=True)
        rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "message_id": out["message_id"],
               "session": hashlib.sha256(session_id.encode()).hexdigest()[:12], "role": role,
               **{k: v for k, v in trace.items() if k != "question"},
               "n_sources": len(out["sources"]), "refused": out["refused"],
               "needs_clarification": out["needs_clarification"], "error": out.get("error")}
        with CHAT_LOG.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
