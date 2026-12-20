"""NL2SQL pipeline: question -> retrieval -> LLM generation -> static validation -> secure execution
-> self-correction -> scope check.

    result = NL2SQL(conn_api, kb).run(question, employee_id=35, role="employee")

The LLM never sees an employee identifier: "me / my team" is expressed with the secure view
`whoami`, whose content comes from the database session context set by the API (step 1).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import psycopg

from app.secure_sql import K_MIN, run_as_user
from rag import embedder

from . import llm
from .retrieve import KnowledgeBase, Retrieved
from .validate import RESTRICTED_RE, validate

MAX_CORRECTIONS = 2
GEN_MODELS = ["openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"]
# LLM table refinement (Datrics), only for ambiguous cases: no validated example (level L3) and more than
# REFINE_MIN candidate tables. Off by default: one extra LLM call, not measured yet (quota).
TABLE_REFINE = os.getenv("NL2SQL_TABLE_REFINE", "0") == "1"
REFINE_MIN = 3
REFINE_SYSTEM = """Tu choisis les tables SQL nécessaires pour répondre à une question RH.
On te donne la question et des tables candidates avec leur description. Garde toutes les tables dont une
colonne sert à filtrer, joindre, regrouper ou afficher le résultat ; écarte les autres. En cas de doute, garde.
Réponds uniquement par un JSON : {"tables": ["..."]}"""
SELF_SCOPED = {"leave_requests", "leave_balances", "training_enrollments", "performance_reviews"}

ROLE_SCOPE = {
    "employee": "employee : il voit l'annuaire et les données de référence, et uniquement SES PROPRES salaires, congés, "
                "soldes, formations et évaluations.",
    "manager": "manager : il voit l'annuaire, ses propres données, et les congés, formations et évaluations de son "
               "équipe (subordonnés directs et indirects). Pas les salaires individuels des autres ; pour une moyenne "
               "de salaire de son équipe, utiliser uniquement la vue agrégée indiquée.",
    "hr_admin": "hr_admin : il voit toutes les données RH (hors données personnelles protégées).",
}

SYSTEM = """Tu es un expert SQL PostgreSQL pour le SIRH de MedNumTrust. Tu écris UNE requête SELECT qui répond à la question.

Règles impératives :
- PostgreSQL uniquement. Une seule requête SELECT (CTE autorisées). Jamais d'écriture.
- Utilise uniquement les tables et colonnes décrites ci-dessous, sans préfixe de schéma.
- Date de référence (« aujourd'hui », « actuel », « cette année ») : DATE '2026-12-01'. N'utilise jamais CURRENT_DATE ni NOW().
- L'utilisateur connecté est donné par la vue whoami. Pour « je / moi / mon / ma / mes / my / me », utilise
  (SELECT employee_id FROM whoami). N'écris jamais d'identifiant numérique de salarié pour désigner l'utilisateur.
- Rôle de l'utilisateur — {scope}
- Solde / jours restants de congés ou de RTT : toujours leave_balances avec la règle R9
  (accrued_days + carried_over_days - taken_days), jamais recalculé depuis leave_requests (des demandes se chevauchent).
- Applique une règle métier seulement quand la question porte sur ce concept. N'ajoute aucun filtre non demandé
  (par exemple, ne te limite aux salariés actifs que si la question parle d'actifs, d'effectif ou de situation actuelle).
- Retourne seulement les colonnes utiles à la réponse, avec des libellés lisibles plutôt que des identifiants.
  Pour une personne : first_name et last_name dans deux colonnes séparées (jamais concaténées).
- Une ligne par élément demandé : si la question demande « qui », une ligne par personne (DISTINCT si besoin).
- Si la question ne peut pas être traitée avec ces tables, réponds "sql": null et explique pourquoi.

Réponds uniquement par un objet JSON : {{"sql": "...", "explanation": "phrase courte"}}"""


@dataclass
class NL2SQLResult:
    status: str                          # ok | empty | unanswerable | refused | failed
    sql: str | None = None
    columns: list = field(default_factory=list)
    rows: list = field(default_factory=list)
    truncated: bool = False
    scope: str = "full"                  # full | self | team  (how far the views restricted the rows)
    message: str | None = None
    level: str | None = None
    best_sim: float | None = None
    examples: list = field(default_factory=list)
    tables: list = field(default_factory=list)     # tables given to the LLM (retrieval)
    sql_tables: list = field(default_factory=list) # tables used by the executed SQL
    attempts: list = field(default_factory=list)   # [{sql, error}]
    corrected: bool = False
    llm_calls: int = 0
    timings: dict = field(default_factory=dict)

    def sql_result(self):
        return {"columns": self.columns, "rows": self.rows} if self.status in ("ok", "empty") else None

    def to_dict(self):
        return asdict(self)


class LLMCache:
    """Optional on-disk cache of LLM answers (benchmarks only: re-runs cost no quota)."""

    def __init__(self, path: Path):
        self.path = path
        self.data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def key(self, messages):
        return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode("utf-8")).hexdigest()[:20]

    def get(self, messages):
        return self.data.get(self.key(messages))

    def put(self, messages, value):
        self.data[self.key(messages)] = value
        self.path.write_text(json.dumps(self.data, ensure_ascii=False, indent=0), encoding="utf-8")


def salary_view(question: str) -> str:
    """R12. A first-person team question normally means direct reports."""
    hierarchy = re.search(r"\b(?:toute (?:ma |la )?hi[ée]rarchie|(?:directs? et )?indirects?|"
                          r"(?:full|entire|whole) hierarchy|indirect reports?)\b", question, re.I)
    excluded = re.search(r"\b(?:sans|sauf|hors|exclu\w*|without|except)\b.{0,32}\bindirect", question, re.I)
    return "hierarchy_salary_stats" if hierarchy and not excluded else "team_salary_stats"


class NL2SQL:
    def __init__(self, conn: psycopg.Connection, kb: KnowledgeBase, cache: LLMCache | None = None,
                 use_examples: bool = True, models: list[str] | None = None, reasoning_effort: str = "low"):
        self.conn, self.kb, self.cache = conn, kb, cache
        self.use_examples, self.models, self.effort = use_examples, models or GEN_MODELS, reasoning_effort

    # ------------------------------------------------------------------ prompt
    def build_messages(self, question: str, role: str, r: Retrieved) -> list[dict]:
        tables = list(dict.fromkeys(r.tables + (["whoami"] if r.first_person or role != "hr_admin" else [])
                                    + ([salary_view(question)] if role == "manager" and "salaries" in r.tables else [])))
        parts = ["## Tables\n" + "\n\n".join(self.kb.table_block(t) for t in tables)]
        if r.rules:
            parts.append("## Règles métier\n" + "\n".join(f"- {x['rule_id']} {x['title']} : {x['body']}" for x in r.rules))
        if r.glossary:
            parts.append("## Glossaire\n" + "\n".join(f"- {g['term']} : {g['definition']}"
                                                      + (f" (SQL : {g['sql_hint']})" if g["sql_hint"] else "")
                                                      for g in r.glossary))
        if r.examples:
            parts.append("## Exemples validés (à adapter à la question, ne pas recopier aveuglément)\n" + "\n\n".join(
                f"Question : {e['question']}\nSQL : {e['sql']}" for e in r.examples))
        return [{"role": "system", "content": SYSTEM.format(scope=ROLE_SCOPE.get(role, ROLE_SCOPE["employee"]))},
                {"role": "user", "content": "\n\n".join(parts) + f"\n\n## Question\n{question}"}]

    def _ask(self, messages) -> tuple[dict, bool]:
        if self.cache and (hit := self.cache.get(messages)) is not None:
            return hit, False
        out, _ = llm.chat_json(messages, purpose="nl2sql_generate", models=self.models,
                               reasoning_effort=self.effort, max_tokens=2000)
        if self.cache:
            self.cache.put(messages, out)
        return out, True

    def refine_tables(self, question: str, r: Retrieved) -> tuple[list[str], int]:
        """Asks the LLM which candidate tables are needed; never adds a table, falls back to all of them."""
        cands = "\n".join(f"- {t} : {self.kb.tables[t]['summary']}" for t in r.tables if t in self.kb.tables)
        try:
            out, _ = llm.chat_json([{"role": "system", "content": REFINE_SYSTEM},
                                    {"role": "user", "content": f"Question : {question}\n\nTables candidates :\n{cands}"}],
                                   purpose="nl2sql_tables", models=self.models, max_tokens=300)
        except llm.LLMError:
            return r.tables, 0
        keep = [t for t in (out.get("tables") or []) if t in r.tables]
        if not keep:
            return r.tables, 1
        return keep + [t for t in self.kb._join_path(keep) if t not in keep], 1

    # ------------------------------------------------------------------ scope check
    @staticmethod
    def scope_of(tables: list[str], role: str) -> tuple[str, str | None]:
        """Detect answers that the views silently restricted (e.g. an employee's 'company average salary'
        computed on his own row). Returns (decision, message)."""
        if role == "hr_admin":
            return "full", None
        self_ref = "whoami" in tables
        if "salaries" in tables and not self_ref:
            return "refused", ("Les salaires individuels des autres salariés ne sont accessibles qu'aux RH. "
                               + ("Pour votre équipe, seule la moyenne agrégée (au moins 5 personnes) est disponible."
                                  if role == "manager" else "Vous pouvez consulter votre propre salaire."))
        if SELF_SCOPED & set(tables) and not self_ref:
            return ("self" if role == "employee" else "team"), None
        return "full", None

    # ------------------------------------------------------------------ main
    def run(self, question: str, employee_id: int, role: str, exclude_examples: set[int] | None = None,
            qvec=None) -> NL2SQLResult:
        t0 = time.perf_counter()
        exact = self.kb.exact_match(question, role, exclude_examples) if self.use_examples else None
        if exact:
            tables = (exact.get("data_sources") or {}).get("tables") or []
            r = Retrieved("L0", 1.0, examples=[{**exact, "sim": 1.0}], stage="exact",
                          tables=[t for t in tables if t in self.kb.tables])
        else:
            r = self.kb.retrieve(question, qvec=qvec, role=role, exclude_examples=exclude_examples,
                                 use_examples=self.use_examples)
        res = NL2SQLResult(status="failed", level=r.level, best_sim=r.best_sim, tables=r.tables,
                           examples=[{"id": e["example_id"], "sim": e["sim"]} for e in r.examples])
        res.timings["retrieve_ms"] = round((time.perf_counter() - t0) * 1000)
        strict = getattr(self.kb, "profile", "") == "datrics_strict"
        if not exact and ((strict and r.tables) or (TABLE_REFINE and r.level == "L3" and len(r.tables) >= REFINE_MIN)):
            r.tables, called = self.refine_tables(question, r)
            res.tables, res.llm_calls = r.tables, res.llm_calls + called
        messages = self.build_messages(question, role, r)
        # L0: literally a validated example -> its SQL is the first attempt, with no LLM call. It still goes
        # through the validator, the scope check and the user's database rights; if it fails, the LLM corrects it.
        llm_ms = exec_ms = 0.0
        for attempt in range(MAX_CORRECTIONS + 1):
            t1 = time.perf_counter()
            try:
                if exact and attempt == 0:
                    out, called = {"sql": exact["sql"]}, False
                else:
                    out, called = self._ask(messages)
            except llm.LLMError as e:
                res.status, res.message = "failed", f"LLM indisponible : {e}"
                break
            res.llm_calls += called
            llm_ms += (time.perf_counter() - t1) * 1000
            sql = out.get("sql") if isinstance(out, dict) else None
            if not sql:
                res.status, res.message = "unanswerable", (out or {}).get("explanation")
                break
            v = validate(sql)
            if not v.ok:
                error = "requête refusée par le contrôle de sécurité : " + "; ".join(v.errors)
                res.attempts.append({"sql": None if RESTRICTED_RE.search(sql) else sql, "error": error})
                if any("restricted" in e for e in v.errors):
                    res.status, res.message = "refused", "Cette donnée est protégée et n'est jamais accessible."
                    break
            else:
                aggregates = {"team_salary_stats", "hierarchy_salary_stats"}.intersection(v.tables)
                if aggregates and (role != "manager" or aggregates != {salary_view(question)}):
                    res.status, res.message = "refused", "Périmètre de l’équipe non confirmé."
                    break
                decision, msg = self.scope_of(v.tables, role)
                if decision == "refused":
                    res.status, res.message, res.sql = "refused", msg, v.sql
                    break
                t2 = time.perf_counter()
                sr = run_as_user(self.conn, employee_id, role, v.sql)
                exec_ms += (time.perf_counter() - t2) * 1000
                if sr.error is None and (sr.k_anonymity or aggregates) and not sr.rows:
                    res.status, res.sql, res.sql_tables = "refused", v.sql, v.tables
                    res.message = (f"Ce résultat est masqué pour protéger les groupes de moins de {K_MIN} personnes "
                                   "(règle de confidentialité des données RH).")
                    break
                if sr.error is None:
                    res.sql, res.columns, res.rows, res.truncated = v.sql, sr.columns, sr.rows, sr.truncated
                    res.status, res.scope, res.corrected = ("ok" if sr.rows else "empty"), decision, attempt > 0
                    res.sql_tables = v.tables
                    break
                error = f"erreur PostgreSQL : {sr.error}"
                res.attempts.append({"sql": v.sql, "error": error})
            if attempt == MAX_CORRECTIONS:
                res.status, res.message = "failed", res.attempts[-1]["error"]
                break
            messages = messages + [{"role": "assistant", "content": json.dumps(out, ensure_ascii=False)},
                                   {"role": "user", "content": f"La requête a échoué ({error}). Corrige-la en respectant "
                                                               "les règles. Réponds uniquement par le JSON."}]
        res.timings.update(llm_ms=round(llm_ms), exec_ms=round(exec_ms),
                           total_ms=round((time.perf_counter() - t0) * 1000))
        return res
