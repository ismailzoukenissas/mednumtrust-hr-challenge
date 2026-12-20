"""Retrieval over the NL2SQL knowledge base (step 4): examples, tables, business rules, glossary.

The KB is small (18 table docs, 18 examples x 7 vectors), so it is loaded once in memory and searched
with numpy; no LLM call is made here.

Levels (thresholds calibrated in kb.thresholds, see benchmarks/kb_report.json):
  L0  the question is literally a stored example (question / paraphrase / normalised form, after case,
      accent and punctuation folding) and the user's role allows it -> the example SQL is used as is
  L1  best example similarity >= reuse_p99_inter   -> known question: its SQL is the main template
  L2  >= fewshot_p95_inter                          -> similar examples used as few-shot templates
  L3  below                                         -> documentation-driven generation (no example)
Tables = union of (example tables, table-document similarity, glossary / entity lexical hits), then
"table refinement": the join path between the selected tables is added (e.g. leave_requests ->
employees -> departments).
"""
from __future__ import annotations

import re
import unicodedata
from collections import deque
from dataclasses import dataclass, field

import numpy as np
import psycopg
from pgvector.psycopg import register_vector

from rag import embedder
from settings import env

# Tuned on table recall / precision (benchmarks/nl2sql_report.json): 4 tables keep recall at 1.0 and halve
# the prompt; the cross-encoder reranker (on tables, and on examples) brought no gain, so it is off.
DEFAULT_PARAMS = {"ex_margin": 0.05, "top_doc": 2, "doc_margin": 0.05, "max_tables": 4,
                  "rerank": False, "rerank_margin": 4.0,
                  # documentation search: "max" = one ranking over every table vector (name, description,
                  # entities, connected tables); "separate" = one ranking per field, top `kind_top` of each
                  # (Datrics: name / main description / entities searched separately, then united)
                  # benchmarks/nl2sql_retrieval_report.json: "separate" raises table recall without examples
                  # from 0.84 to 0.96 (dev) and 0.80 to 0.91 (held-out set), precision 0.60 -> ~0.50
                  "doc_search": "separate", "kinds": ("name", "description", "entities", "connected_tables"),
                  "kind_top": 1,
                  # cross-encoder reordering of the candidate examples (level still decided by the cosine):
                  # off, it lowers the top-1 example on new wordings from 18/18 to 15/18
                  "ex_rerank": False,
                  # example search: "max" = best similarity over every vector of an example (question,
                  # paraphrases, normalised forms); "progressive" (Datrics) = the user question normalised
                  # by rules (<ANNEE>, <CODE_SALARIE>...) is matched against the normalised forms (N), then the
                  # normalised form + main clause (N+M), then the expanded cloud; the first stage that reaches
                  # the reuse threshold decides
                  "ex_search": "max",
                  # documentation multi-query: the question is also split on "par / et / by / per / and" and
                  # each part searched separately (field by field)
                  "multi_query": False}
_CITIES = r"(?:paris|lyon|tunis|marseille|lille|bordeaux|toulouse|nantes)"
_NORMALISE = [
    (re.compile(r"\b(?:le |au |du )?(?:1er|\d{1,2}) (?:janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|"
                r"septembre|octobre|novembre|décembre|decembre) (?:19|20)\d{2}\b", re.I), "<DATE>"),
    (re.compile(r"\b\d{1,2}/\d{1,2}/(?:19|20)\d{2}\b"), "<DATE>"),
    (re.compile(r"\bMNT-\d{3,5}\b", re.I), "<CODE_SALARIE>"),
    (re.compile(r"\b(poste|offre|posting|job)\s+(?:n°\s*|numéro\s*|number\s*|#)?\d+\b", re.I), r"\1 <ID_POSTE>"),
    (re.compile(r"\b(?:19|20)\d{2}\b"), "<ANNEE>"),
    (re.compile(r"\b" + _CITIES + r"\b", re.I), "<VILLE>"),
]


def normalise_question(q: str) -> str:
    """Rule-based version of the Datrics normalisation: parameters replaced by the KB placeholders."""
    for pat, sub in _NORMALISE:
        q = pat.sub(sub, q)
    return q
ROLE_RANK = {"employee": 0, "manager": 1, "hr_admin": 2}
# The definition every query on a table must respect (other rules come from keywords / glossary / examples).
# R1 (active employee) is NOT attached to `employees`: it must only be applied when the question is
# about active staff / headcount (keyword "effectif", "salarié actif"...), see SQL-006 in nl2sql_report.json.
CORE_RULES = {"salaries": ("R4", "R5"), "leave_balances": ("R9",), "leave_requests": ("R10",),
              "training_enrollments": ("R11",), "job_postings": ("R13",)}
FIRST_PERSON = re.compile(r"\b(je|j'|moi|mon|ma|mes|me|m'|my|me|mine|i|i'm|am i|do i)\b", re.I)

# Views that are not in the KB documentation but can be used by the generator.
EXTRA_DOCS = {
    "whoami": ("L'utilisateur connecté : une seule ligne (employee_id, role, reference_date). À utiliser pour "
               "« je / moi / mon / mes » : (SELECT employee_id FROM whoami).", []),
    "team_salary_stats": ("Statistique salariale agrégée de l'équipe (salariés directs actifs CDI et CDD uniquement) du manager "
                          "connecté : une ligne (n_employees, avg_base_salary), uniquement si au moins 5 personnes "
                          "(k-anonymat). Périmètre par défaut de la règle R12.",
                          [{"name": "n_employees", "type": "bigint", "description": "Nombre de salariés"},
                           {"name": "avg_base_salary", "type": "numeric", "description": "Salaire de base moyen actuel"}]),
}


EXTRA_DOCS["hierarchy_salary_stats"] = (
    "Moyenne de toute la hiérarchie active CDI/CDD, seulement sur demande explicite.",
    EXTRA_DOCS["team_salary_stats"][1],
)


def norm_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s.lower().replace("’", "'"))
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    return " " + re.sub(r"[^a-z0-9]+", " ", s).strip() + " "


def term_in(term: str, nq: str) -> bool:
    """Multi-word glossary term found in a normalised question, tolerant to plural / gender endings:
    "jeune pousse" matches "jeunes pousses", "pionnier" matches "pionnieres"."""
    tw, qw = norm_text(term).split(), nq.split()
    if not tw:
        return False
    ok = lambda t, q: q.startswith(t) and len(q) - len(t) <= 3 if len(t) >= 4 else q == t
    return any(all(ok(t, q) for t, q in zip(tw, qw[i:i + len(tw)])) for i in range(len(qw) - len(tw) + 1))


@dataclass
class Retrieved:
    level: str
    best_sim: float
    examples: list[dict] = field(default_factory=list)      # {id, sim, question, sql, ...}
    candidates: list[tuple[int, float]] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    table_scores: dict = field(default_factory=dict)
    added_for_join: list[str] = field(default_factory=list)
    rules: list[dict] = field(default_factory=list)
    glossary: list[dict] = field(default_factory=list)
    first_person: bool = False
    stage: str = ""                                          # example-search stage that decided (N, N+M, expanded)


def query_parts(question, entity_map, glossary):
    """Deterministic N/M/E projection. Never send questions to a second provider here."""
    normalized = normalise_question(question)
    main = re.split(r"\s+(?:par|pour|depuis|en|au|by|for|since|in|during|at)\s+",
                    normalized, maxsplit=1, flags=re.I)[0]
    nq = norm_text(question)
    terms = [e for e, *_ in entity_map] + [g["term"] for g in glossary]
    entities = sorted({t for t in terms if t and term_in(t, nq)})
    return normalized, main, " ".join(entities)


class KnowledgeBase:
    def __init__(self, conn: psycopg.Connection, model_tag: str | None = None, **params):
        register_vector(conn)
        self.params = {**DEFAULT_PARAMS, **params}
        self.profile = env("NL2SQL_PROFILE", "optimized")
        if self.profile not in ("optimized", "datrics_strict"):
            raise ValueError("NL2SQL_PROFILE must be optimized or datrics_strict")
        if self.profile == "datrics_strict":
            self.params.update(ex_search="progressive", ex_rerank=True, multi_query=True, doc_search="separate")
        tag = model_tag or embedder.EMBED_TAG
        self.thresholds = dict(conn.execute("SELECT name, value FROM kb.thresholds WHERE model = %s", (tag,)).fetchall())
        cols = ["table_name", "summary", "purpose", "dependencies_thoughts", "keys", "connected_tables", "columns",
                "strong_entities", "category"]
        self.tables = {r[0]: dict(zip(cols, r)) for r in conn.execute(f"SELECT {', '.join(cols)} FROM kb.table_docs")}
        ecols = ["example_id", "question", "sql", "normalized_question", "main_clause", "details", "data_sources",
                 "operations", "min_role"]
        self.examples = {r[0]: dict(zip(ecols, r)) for r in conn.execute(
            f"SELECT {', '.join(ecols)} FROM kb.examples WHERE status = 'active'")}
        rows = conn.execute("""SELECT example_id, embedding, kind FROM kb.example_embeddings
                               WHERE model = %s AND example_id IN (SELECT example_id FROM kb.examples WHERE status='active')""",
                            (tag,)).fetchall()
        self.ex_ids = np.array([r[0] for r in rows])
        self.ex_kinds = np.array([r[2] for r in rows])
        self.ex_vecs = np.vstack([np.asarray(r[1].to_list() if hasattr(r[1], "to_list") else r[1], dtype=np.float32)
                                  for r in rows]) if rows else np.zeros((0, 1))
        rows = conn.execute("SELECT table_name, embedding, kind FROM kb.table_doc_embeddings WHERE model = %s", (tag,)).fetchall()
        self.td_names = [r[0] for r in rows]
        self.td_kinds = [r[2] for r in rows]
        self.td_vecs = np.vstack([np.asarray(r[1].to_list() if hasattr(r[1], "to_list") else r[1], dtype=np.float32)
                                  for r in rows])
        self.rules = [dict(zip(["rule_id", "title", "body", "sql_hint", "tables", "keywords"], r)) for r in conn.execute(
            "SELECT rule_id, title, body, sql_hint, tables, keywords FROM kb.business_rules WHERE status='active' ORDER BY rule_id")]
        self.glossary = [dict(zip(["term", "definition", "sql_hint"], r)) for r in conn.execute(
            "SELECT term, definition, sql_hint FROM kb.glossary WHERE status = 'active'")]
        self.entity_map = conn.execute("SELECT entity, kind, table_name, weight FROM kb.entity_table_map").fetchall()
        self.graph = {t: set(d["connected_tables"] or []) & set(self.tables) for t, d in self.tables.items()}
        # literal forms of every example, for the exact-match level L0
        self.exact: dict[str, int] = {}
        for eid, content in conn.execute(
                """SELECT DISTINCT example_id, content FROM kb.example_embeddings
                   WHERE kind IN ('question', 'paraphrase', 'normalized') AND model = %s""", (tag,)):
            if eid in self.examples:
                self.exact.setdefault(self.literal(content), eid)
        for eid, ex in self.examples.items():
            self.exact.setdefault(self.literal(ex["question"]), eid)

    @staticmethod
    def literal(text: str) -> str:
        return " ".join(re.findall(r"[a-z0-9]+", norm_text(text)))

    def exact_match(self, question: str, role: str, exclude: set[int] | None = None) -> dict | None:
        eid = self.exact.get(self.literal(question))
        if eid is None or (exclude and eid in exclude):
            return None
        ex = self.examples[eid]
        if ROLE_RANK.get(role, -1) < ROLE_RANK.get(ex.get("min_role") or "employee", 99):
            return None
        return ex

    # ------------------------------------------------------------------ helpers
    def _join_path(self, selected: list[str]) -> list[str]:
        """Add the intermediate tables needed to connect the selected tables (BFS in the FK graph)."""
        if not selected:
            return []
        comp, added = {selected[0]}, []
        for t in selected[1:]:
            if t in comp or t not in self.graph:
                comp.add(t)
                continue
            prev, q, found = {t: None}, deque([t]), None
            while q:
                n = q.popleft()
                if n in comp:
                    found = n
                    break
                for m in self.graph.get(n, ()):
                    if m not in prev:
                        prev[m] = n
                        q.append(m)
            comp.add(t)
            n = prev.get(found) if found else None
            while n is not None and n != t:
                if n not in comp:
                    comp.add(n); added.append(n)
                n = prev.get(n)
        return added

    # ------------------------------------------------------------------ main
    def retrieve(self, question: str, qvec: np.ndarray | None = None, role: str = "employee",
                 exclude_examples: set[int] | None = None, use_examples: bool = True) -> Retrieved:
        qvec = embedder.embed([question], kind="query")[0] if qvec is None else qvec
        nq = norm_text(question)
        th = self.thresholds
        strict = self.profile == "datrics_strict"
        if strict:
            normalized, main, entities = query_parts(question, self.entity_map, self.glossary)
            both = f"{normalized} — {main}"
            parts = list(dict.fromkeys(x for x in (normalized, main, entities) if x))
            vectors = {question: qvec}
            extra = [x for x in dict.fromkeys(parts + [both]) if x not in vectors]
            if extra:
                vectors.update(zip(extra, embedder.embed(extra, kind="query")))
        # examples: best similarity over each example's cloud
        def best_over(vec, kinds=None):
            out = {}
            sims = self.ex_vecs @ vec
            for eid, kind, s in zip(self.ex_ids, self.ex_kinds, sims):
                if (exclude_examples and int(eid) in exclude_examples) or (kinds and kind not in kinds):
                    continue
                ex = self.examples.get(int(eid))
                if not ex or ROLE_RANK.get(role, -1) < ROLE_RANK.get(ex.get("min_role") or "employee", 99):
                    continue
                out[int(eid)] = max(out.get(int(eid), -1.0), float(s))
            return sorted(out.items(), key=lambda x: -x[1])

        ranked, stage = [], "expanded"
        if use_examples and len(self.ex_ids):
            if strict:
                for stage, kinds, vec, threshold in (
                    ("N", {"normalized"}, vectors[normalized], th["fewshot_p95_inter"]),
                    ("N+M", {"normalized_main"}, vectors[both], th["reuse_p99_inter"]),
                    ("expanded", None, qvec, th["intra_p01"]),
                ):
                    ranked = [r for r in best_over(vec, kinds) if r[1] >= threshold]
                    if ranked:
                        break
            elif self.params["ex_search"] == "progressive":
                nq_text = normalise_question(question)
                nvec = qvec if nq_text == question else embedder.embed([nq_text], kind="query")[0]
                for stage, kinds, vec in (("N", {"normalized"}, nvec), ("N+M", {"normalized_main"}, nvec),
                                          ("expanded", None, qvec)):
                    ranked = best_over(vec, kinds)
                    if ranked and ranked[0][1] >= th.get("reuse_p99_inter", 0.72):
                        break
            else:
                ranked = best_over(qvec)
        top = ranked[0][1] if ranked else 0.0
        if self.params["ex_rerank"] and len(ranked) > 1 and (not strict or stage == "expanded"):     # reorder the 5 nearest by the cross-encoder
            head = ranked[:5]
            ce = embedder.rerank_scores(question, [self.examples[e]["question"] for e, _ in head])
            ranked = [r for _, r in sorted(zip(ce, head), key=lambda x: -x[0])] + ranked[5:]
        if strict:
            level = ("L1" if stage != "expanded" else "L2") if ranked else "L3"
            chosen = ranked[:3]
        elif top >= th.get("reuse_p99_inter", 0.72):
            level, chosen = "L1", [r for r in ranked[:3] if r[1] >= th.get("fewshot_p95_inter", 0.59)]
        elif top >= th.get("fewshot_p95_inter", 0.59):
            level, chosen = "L2", [r for r in ranked[:3] if r[1] >= th.get("intra_p01", 0.588)]
        else:
            level, chosen = "L3", []
        examples = [{**self.examples[eid], "sim": round(s, 4)} for eid, s in chosen]

        # tables: candidates from the three sources, each with a score
        p = self.params
        scores: dict[str, float] = {}
        for ex in examples:
            if ex["sim"] >= top - p["ex_margin"]:
                for t in (ex["data_sources"] or {}).get("tables", []):
                    scores[t] = max(scores.get(t, 0), ex["sim"])
        td = self.td_vecs @ qvec
        if p["doc_search"] == "separate":
            queries = [td]
            if strict:
                queries = [self.td_vecs @ vectors[x] for x in parts]
            elif p["multi_query"]:
                parts = [x.strip() for x in re.split(r"\b(?:par|et|by|per|and)\b", question, flags=re.I) if len(x.strip()) > 3]
                if len(parts) > 1:
                    queries += [self.td_vecs @ v for v in embedder.embed(parts, kind="query")]
            for tdq in queries:
                for kind in p["kinds"]:
                    per = sorted(((float(s), n) for n, k, s in zip(self.td_names, self.td_kinds, tdq) if k == kind), reverse=True)
                    for s, n in per[:p["kind_top"]]:
                        if s >= per[0][0] - p["doc_margin"]:
                            scores[n] = max(scores.get(n, 0), s)
        else:
            doc_best = {}
            for n, s in zip(self.td_names, td):
                doc_best[n] = max(doc_best.get(n, -1.0), float(s))
            doc_ranked = sorted(doc_best.items(), key=lambda x: -x[1])
            for n, s in doc_ranked[:p["top_doc"]]:
                if s >= doc_ranked[0][1] - p["doc_margin"]:
                    scores[n] = max(scores.get(n, 0), s)
        glossary = [g for g in self.glossary if term_in(g["term"], nq)]
        lex = {}
        for ent, kind, t, w in self.entity_map:
            ne = norm_text(ent)
            if len(ne.strip()) >= 4 and ne in nq and t in self.tables:
                lex[t] = lex.get(t, 0) + (1.0 if kind == "major" else 0.5) * min(w, 1.0)
        for t, w in lex.items():
            if w >= 1.0:
                scores[t] = max(scores.get(t, 0), 0.6 + min(w, 3) / 10)
        if p["rerank"] and len(scores) > 1:                 # cross-encoder on (question, table description)
            names = list(scores)
            ce = embedder.rerank_scores(question, [self._table_text(n) for n in names])
            order = [n for _, n in sorted(zip(ce, names), key=lambda x: -x[0])]
            keep = [n for n, s in zip(names, ce) if s >= max(ce) - p["rerank_margin"]]
            scores = {n: scores[n] for n in order if n in keep or n in lex}
        tables = [t for t, _ in sorted(scores.items(), key=lambda x: -x[1])][:p["max_tables"]]
        added = self._join_path(tables)
        tables = tables + added
        # rules: keyword / glossary hits, rules cited by the retrieved examples, core rule of each table
        cited = {m for ex in examples for m in re.findall(r"R\d+", ex.get("details") or "")}
        rules = []
        for r in self.rules:                                  # prefix match: "active employee" ~ "active employees"
            kw_hit = any(" " + norm_text(k).strip() in nq for k in (r["keywords"] or []) if len(k) >= 3)
            gl_hit = any(re.search(rf"\b{r['rule_id']}\b", g["definition"] or "") for g in glossary)
            core = any(r["rule_id"] in CORE_RULES.get(t, ()) for t in tables)
            if kw_hit or gl_hit or core or r["rule_id"] in cited:
                rules.append(r)
                if strict and (kw_hit or gl_hit or r["rule_id"] in cited):
                    for name in r["tables"] or []:
                        if name in self.tables and name not in tables:
                            tables.append(name)
        if strict:
            bridges = self._join_path(tables)
            tables.extend(bridges)
            added.extend(bridges)
        return Retrieved(level=level, stage=stage, best_sim=round(top, 4), examples=examples, candidates=ranked[:5],
                         tables=tables, table_scores={t: round(scores.get(t, 0), 3) for t in tables},
                         added_for_join=added, rules=rules, glossary=glossary,
                         first_person=bool(FIRST_PERSON.search(question)))

    def _table_text(self, name: str) -> str:
        d = self.tables[name]
        return f"{name}: {d['summary']} {d.get('purpose') or ''} Entités : {', '.join(d['strong_entities'] or [])}"

    # ------------------------------------------------------------------ prompt material
    def table_block(self, name: str) -> str:
        if name in EXTRA_DOCS:
            desc, cols = EXTRA_DOCS[name]
            lines = [f"### {name}", desc]
        else:
            d = self.tables[name]
            desc, cols = d["summary"], d["columns"]
            lines = [f"### {name}", desc]
            if d.get("dependencies_thoughts"):
                lines.append(f"Jointures / pièges : {d['dependencies_thoughts']}")
        for c in cols:
            sv = f" — valeurs : {', '.join(c['sample_values'])}" if c.get("sample_values") else ""
            lines.append(f"- {c['name']} ({c.get('type', '')}) : {c['description']}{sv}")
        if name in self.tables and (self.tables[name]["keys"] or {}).get("foreign"):
            lines.append("Clés étrangères : " + ", ".join(f"{f['column']} → {f['references']}"
                                                         for f in self.tables[name]["keys"]["foreign"]))
        return "\n".join(lines)
