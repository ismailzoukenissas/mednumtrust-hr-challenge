"""Build the NL2SQL knowledge base (Datrics Text2SQL, arXiv:2506.12234) into the `kb` schema.

  python -m nl2sql.kb_build            (run from solution/; needs GROQ_API_KEY in solution/.env)

Stages
  1. Table documentation   data_dictionary.md + foreign keys + low-cardinality sample values
                           + LLM (summary, purpose, dependencies_thoughts, category)
  2. Entity voting         the LLM lists the entities of every table N_VOTES times (temperature > 0);
                           entities seen in >= MIN_VOTES samples become `strong_entities`
  3. Examples              V (tables/columns) and O (operations) parsed from the SQL with sqlglot;
                           LLM: normalized question N, entities E, main clause M + details, paraphrases
  4. Validation            every example executed through the secure views (as hr_admin) and compared
                           with the same query on the raw tables
  5. Domain instructions   business rules R1-R16, seed glossary, entity -> table map
  6. Embeddings (bge-m3)   4 per table document, a "cloud" per example (question, N, N+M, paraphrases)
  7. Thresholds            intra-group vs inter-group similarity distributions -> P99 / P95 / P01

LLM answers are cached in data/kb_llm_cache.json: re-running the build costs no API quota.
The restricted tables employee_private and app_config are deliberately left out of the KB:
the SQL generator never learns that they exist.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import re
import statistics
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import psycopg
import sqlglot
from pgvector.psycopg import register_vector
from sqlglot import exp

from settings import db_url

from app.secure_sql import _jsonable, run_as_user
from rag import embedder

from . import llm

SOL = Path(__file__).resolve().parents[1]
ROOT = SOL.parent
SEED = ROOT / "data" / "nl2sql_seed"
CACHE = SOL / "data" / "kb_llm_cache.json"
REPORT = SOL / "benchmarks" / "kb_report.json"

N_VOTES, MIN_VOTES = 5, 3
EXCLUDED_TABLES = {"employee_private", "app_config"}
HR_ADMIN_ID = 13
SENSITIVE_TABLES = {"salaries", "performance_reviews", "leave_requests", "leave_balances", "training_enrollments"}
# Columns never sampled for example values (personal or free text).
NO_SAMPLE = {"first_name", "last_name", "work_email", "employee_code", "birth_date", "candidate_ref", "comments",
             "national_id", "iban", "personal_email", "phone", "home_address", "medical_notes"}
CATEGORIES = ["organisation", "personnes", "rémunération", "temps et absences", "formation", "performance",
              "recrutement", "politiques RH (documents)"]

# Tables built from the documents (step 2), exposed through secure views with the same name.
DOC_TABLES = {
    "expense_caps": ("Plafonds de remboursement des frais professionnels (repas, hôtel, taxi, kilométrique…) par "
                     "ville, extraits de la note de frais FIN-PROC-011 (version 2026.2).",
                     {"item": "Poste de dépense (ex. 'Repas (par repas, midi ou soir)', 'Nuit d'hôtel').",
                      "location": "Ville ou zone : Paris, Lyon, Tunis, Autres villes.",
                      "amount": "Plafond de remboursement.", "currency": "EUR ou TND.",
                      "condition": "Condition d'application en texte libre.",
                      "source_id": "Document source (citation).", "locator": "Emplacement dans le document."}),
    "leave_entitlements": ("Congés pour événements familiaux (mariage, naissance, décès…) et jours supplémentaires "
                           "liés à l'ancienneté, extraits de la politique congés RH-POL-004.",
                           {"event": "Événement ou tranche d'ancienneté.", "days": "Nombre de jours accordés.",
                            "unit": "Unité (jours ouvrés, jours / an).", "scope": "Type de droit (événement, ancienneté).",
                            "condition": "Justificatif ou condition.", "source_id": "Document source (citation).",
                            "locator": "Emplacement dans le document."}),
    "telework_rules": ("Nombre maximum de jours de télétravail par semaine selon la famille de métiers, extrait de la "
                       "politique de télétravail v3 (en vigueur depuis le 1er mars 2026).",
                       {"job_family": "Famille de métiers ; correspond à job_positions.job_family.",
                        "family_group": "Libellé de la ligne dans la politique (ex. 'Ingénierie, Data, Produit').",
                        "max_days_per_week": "Jours de télétravail maximum par semaine.",
                        "remark": "Remarque (ex. présence obligatoire le mardi).",
                        "source_id": "Document source (citation).", "locator": "Emplacement dans le document."}),
    "mutuelle_rates": ("Cotisations mensuelles de la mutuelle santé par formule (Isolé, Duo, Famille) avec la part "
                       "salarié et la part employeur, extraites de l'accord mutuelle 2025 (scan).",
                       {"formula": "Formule : Isole, Duo, Famille.", "monthly_total": "Cotisation mensuelle totale.",
                        "employee_share": "Part salarié par mois.", "employer_share": "Part employeur par mois.",
                        "currency": "Devise.", "method": "Méthode de calcul de la part employeur.",
                        "source_id": "Document source (citation).", "locator": "Emplacement dans le document."}),
}
LOGICAL_LINKS = {"telework_rules": [("job_family", "job_positions.job_family")]}


# ============================================================================ cache
def _load_cache():
    return json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}


def cached_llm(cache: dict, key: str, payload: str, fn):
    h = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]
    if key in cache and cache[key]["input_sha"] == h:
        return cache[key]["output"]
    out = fn()
    cache[key] = {"input_sha": h, "output": out, "at": time.strftime("%Y-%m-%d %H:%M:%S")}
    CACHE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return out


# ============================================================================ 1. table docs
def parse_dictionary() -> dict[str, dict]:
    text = (SEED / "data_dictionary.md").read_text(encoding="utf-8")
    tables = {}
    for block in re.split(r"\n## ", text)[1:]:
        name, _, body = block.partition("\n")
        name = name.strip()
        if name in EXCLUDED_TABLES:
            continue
        summary = body.split("\n|")[0].strip()
        cols = [{"name": m[0], "type": m[1], "description": m[2].strip()}
                for m in re.findall(r"^\| (\w+) \| ([\w(),]+) \| (.+?) \|$", body, re.M)]
        tables[name] = {"summary_raw": summary, "columns": cols, "raw_doc": "## " + block.strip(), "source": "hris"}
    for name, (summary, cols) in DOC_TABLES.items():
        tables[name] = {"summary_raw": summary, "source": "documents",
                        "columns": [{"name": c, "type": "", "description": d} for c, d in cols.items()],
                        "raw_doc": f"## {name}\n\n{summary}\n" + "\n".join(f"- {c}: {d}" for c, d in cols.items())}
    return tables


def add_keys_and_samples(conn, tables):
    fks = conn.execute("""
        SELECT tc.table_name, kcu.column_name, ccu.table_name, ccu.column_name
        FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu USING (constraint_schema, constraint_name)
        JOIN information_schema.constraint_column_usage ccu USING (constraint_schema, constraint_name)
        WHERE tc.constraint_type = 'FOREIGN KEY' AND tc.table_schema = 'public'""").fetchall()
    pks = conn.execute("""
        SELECT tc.table_name, kcu.column_name FROM information_schema.table_constraints tc
        JOIN information_schema.key_column_usage kcu USING (constraint_schema, constraint_name)
        WHERE tc.constraint_type = 'PRIMARY KEY' AND tc.table_schema IN ('public', 'docs')""").fetchall()
    for t in tables.values():
        t["keys"] = {"primary": [], "foreign": []}
        t["connected_tables"] = set()
    for tbl, col in pks:
        if tbl in tables:
            tables[tbl]["keys"]["primary"].append(col)
    for tbl, col, rtbl, rcol in fks:
        if tbl in tables and rtbl in tables:
            tables[tbl]["keys"]["foreign"].append({"column": col, "references": f"{rtbl}.{rcol}"})
            tables[tbl]["connected_tables"].add(rtbl)
            tables[rtbl]["connected_tables"].add(tbl)
    for tbl, links in LOGICAL_LINKS.items():
        for col, ref in links:
            tables[tbl]["keys"]["foreign"].append({"column": col, "references": ref, "logical": True})
            tables[tbl]["connected_tables"].add(ref.split(".")[0])
            tables[ref.split(".")[0]]["connected_tables"].add(tbl)
    # sample values of low-cardinality, non-personal text columns (helps the LLM write correct literals)
    for name, t in tables.items():
        schema = "docs" if t["source"] == "documents" else "public"
        types = dict(conn.execute("""SELECT column_name, data_type FROM information_schema.columns
                                     WHERE table_schema = %s AND table_name = %s""", (schema, name)).fetchall())
        for c in t["columns"]:
            c["type"] = c["type"] or types.get(c["name"], "")
            if c["name"] in NO_SAMPLE or types.get(c["name"]) not in ("character varying", "text"):
                continue
            vals = [r[0] for r in conn.execute(
                f'SELECT DISTINCT "{c["name"]}" FROM {schema}."{name}" WHERE "{c["name"]}" IS NOT NULL LIMIT 16').fetchall()]
            if 0 < len(vals) <= 15 and c["name"] not in ("source_id", "locator", "condition", "remark"):
                c["sample_values"] = sorted(map(str, vals))
        t["connected_tables"] = sorted(t["connected_tables"])


def compact_doc(name, t) -> str:
    lines = [f"### {name}", t["summary_raw"]]
    for c in t["columns"]:
        sv = f" Valeurs : {', '.join(c['sample_values'])}." if c.get("sample_values") else ""
        lines.append(f"- {c['name']} ({c['type']}) : {c['description']}{sv}")
    if t["keys"]["foreign"]:
        lines.append("Clés étrangères : " + ", ".join(f"{f['column']} → {f['references']}" for f in t["keys"]["foreign"]))
    return "\n".join(lines)


DOC_PROMPT = """Tu documentes la base de données RH de l'entreprise MedNumTrust pour un système NL2SQL.
Pour chaque table ci-dessous, produis :
- "summary" : 1 à 2 phrases en français, ce que contient la table (granularité : « une ligne par … ») ;
- "purpose" : à quelles questions métier la table permet de répondre (1 à 2 phrases) ;
- "dependencies_thoughts" : comment la joindre aux autres tables et les pièges à éviter (règles de calcul, colonnes de date, filtres indispensables) ;
- "category" : une valeur parmi {categories}.
N'invente aucune colonne. Réponds par un objet JSON {{"tables": {{"<nom_table>": {{"summary": ..., "purpose": ..., "dependencies_thoughts": ..., "category": ...}}}}}}.

Règles métier utiles :
{rules}

Tables :
{docs}"""

ENTITY_PROMPT = """Base RH de MedNumTrust. Pour chaque table ci-dessous, liste 8 à 15 entités métier : les mots ou expressions courtes (en minuscules) qu'un salarié, un manager ou un RH emploierait dans une question et qui désignent ce que contient la table.
Mélange français et anglais, synonymes et termes familiers (ex. « effectif », « headcount », « paie »).
Réponds par un objet JSON {{"entities": {{"<nom_table>": ["...", ...]}}}}.

{docs}"""


def llm_table_docs(cache, tables, rules_text):
    names = list(tables)
    out = {}
    for i in range(0, len(names), 7):                     # batches stay under the 8k tokens/minute limit
        batch = names[i:i + 7]
        docs = "\n\n".join(compact_doc(n, tables[n]) for n in batch)
        prompt = DOC_PROMPT.format(categories=CATEGORIES, rules=rules_text, docs=docs)
        res = cached_llm(cache, f"table_docs_{i}", prompt, lambda: llm.chat_json(
            [{"role": "user", "content": prompt}], purpose="kb_table_docs", max_tokens=6000)[0])
        out.update(res["tables"])
    return out


def norm_entity(e: str) -> str:
    return re.sub(r"\s+", " ", e.strip().lower().replace("’", "'"))


def entity_key(e: str) -> str:
    """Voting key: accents, case and plural marks do not split votes ('salariés' = 'salarie')."""
    s = unicodedata.normalize("NFKD", norm_entity(e))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).replace("-", " ")
    return " ".join(w[:-1] if len(w) > 3 and w[-1] in "sx" else w for w in s.split())


OFFLINE_MODEL = ["openai/gpt-oss-120b"]                   # one model for every KB sample (comparable votes)


def llm_entity_votes(cache, tables):
    docs = "\n\n".join(f"### {n}\n{t['summary_raw']}\nColonnes : {', '.join(c['name'] for c in t['columns'])}"
                       for n, t in tables.items())
    prompt = ENTITY_PROMPT.format(docs=docs)
    samples = []
    for k in range(N_VOTES):
        res = cached_llm(cache, f"entities_vote_{k}", prompt, lambda: llm.chat_json(
            [{"role": "user", "content": prompt}], purpose="kb_entity_vote", temperature=0.9, max_tokens=6000,
            models=OFFLINE_MODEL, max_wait=600)[0])
        samples.append({t: [norm_entity(e) for e in v] for t, v in res["entities"].items() if t in tables})
    votes, stability = {}, {}
    for t in tables:
        surface = defaultdict(Counter)                      # key -> surface forms seen
        sets = []
        for s in samples:
            keys = set()
            for e in s.get(t, []):
                surface[entity_key(e)][e] += 1
                keys.add(entity_key(e))
            sets.append(keys)
        c = Counter(k for s in sets for k in s)
        votes[t] = {surface[k].most_common(1)[0][0]: n for k, n in c.most_common()}
        jac = [len(a & b) / len(a | b) for a, b in itertools.combinations(sets, 2) if a | b]
        stability[t] = {"union": len(c), "strong": sum(1 for v in c.values() if v >= MIN_VOTES),
                        "mean_pairwise_jaccard": round(statistics.mean(jac), 3) if jac else 0.0}
    return votes, stability


# ============================================================================ 3. examples
AGG = {exp.Count: "COUNT", exp.Sum: "SUM", exp.Avg: "AVG", exp.Min: "MIN", exp.Max: "MAX", exp.Round: "ROUND"}


def analyse_sql(sql: str) -> tuple[dict, list[str]]:
    """V (tables, columns) and O (operations) from the SQL abstract syntax tree."""
    tree = sqlglot.parse_one(sql, read="postgres")
    ctes = {c.alias_or_name for c in tree.find_all(exp.CTE)}
    alias = {}
    for t in tree.find_all(exp.Table):
        if t.name not in ctes:
            alias[t.alias_or_name] = t.name
            alias[t.name] = t.name
    tables = sorted({t.name for t in tree.find_all(exp.Table) if t.name not in ctes})
    cols = set()
    for c in tree.find_all(exp.Column):
        tbl = alias.get(c.table) if c.table else (tables[0] if len(tables) == 1 else None)
        if tbl:
            cols.add(f"{tbl}.{c.name}")
    ops = set()
    for cls, name in AGG.items():
        if tree.find(cls):
            ops.add(name)
    joins = list(tree.find_all(exp.Join))
    if joins:
        ops.add("JOIN")
        names = [t.name for t in tree.find_all(exp.Table)]
        if len(names) != len(set(names)):
            ops.add("SELF JOIN")
    for cls, name in ((exp.Where, "WHERE"), (exp.Group, "GROUP BY"), (exp.Order, "ORDER BY"), (exp.With, "CTE"),
                      (exp.Between, "BETWEEN"), (exp.Distinct, "DISTINCT"), (exp.Limit, "LIMIT"), (exp.Is, "IS NULL"),
                      (exp.In, "IN"), (exp.Having, "HAVING")):
        if tree.find(cls):
            ops.add(name)
    if any(isinstance(s.parent, (exp.Where, exp.EQ, exp.Paren)) or s.find_ancestor(exp.Where)
           for s in tree.find_all(exp.Subquery)):
        ops.add("SUBQUERY")
    if tree.find(exp.Add) or tree.find(exp.Sub):
        ops.add("ARITHMETIC")
    return {"tables": tables, "columns": sorted(cols)}, sorted(ops)


def min_role(tables: list[str]) -> str:
    return "hr_admin" if SENSITIVE_TABLES & set(tables) else "employee"


EXAMPLE_PROMPT = """Tu prépares des exemples question → SQL pour un système NL2SQL RH (méthode Datrics Text2SQL).
Pour chaque exemple, produis :
- "normalized_question" (N) : la question reformulée en français standard, explicite, où chaque valeur précise est remplacée par un marqueur typé (<VILLE>, <ANNEE>, <DATE>, <CODE_SALARIE>, <NOM_PERSONNE>, <ID_POSTE>, <DEPARTEMENT>…) ;
- "entities" (E) : les entités métier de la question (minuscules) ;
- "main_clause" (M) : ce qui est calculé, en une phrase courte (ex. « nombre de salariés actifs ») ;
- "details" : filtres, regroupements, tris et règles métier appliqués ;
- "paraphrases" : 4 reformulations de la question ORIGINALE, telles qu'un utilisateur les taperait : 2 en français (une formelle, une familière), 2 en anglais. Varie le vocabulaire. Les paraphrases ne contiennent AUCUN marqueur <...> : elles reprennent les valeurs réelles de la question (année, nom, ville, code, numéro de poste).
Réponds par un objet JSON {{"examples": {{"<id>": {{"normalized_question": ..., "entities": [...], "main_clause": ..., "details": ..., "paraphrases": [...]}}}}}}
avec EXACTEMENT les identifiants suivants : {ids}. Chaque réponse doit porter sur la question de son identifiant.

Règles métier : {rules}

Exemples :
{items}"""

EX_BATCH = 3


def _check_examples(res, batch):
    ex = res.get("examples", {}) if isinstance(res, dict) else {}
    problems = [e["id"] for e in batch if e["id"] not in ex or not ex[e["id"]].get("normalized_question")
                or len(ex[e["id"]].get("paraphrases", [])) < 4
                or any("<" in p for p in ex[e["id"]].get("paraphrases", []))]
    if set(ex) - {e["id"] for e in batch}:
        problems.append("unexpected ids " + ",".join(sorted(set(ex) - {e["id"] for e in batch})))
    return problems


def llm_examples(cache, examples, rules_text):
    out = {}
    for i in range(0, len(examples), EX_BATCH):
        batch = examples[i:i + EX_BATCH]
        items = "\n\n".join(f"[{e['id']}] Question : {e['question']}\nSQL : {e['sql']}\nTables : {', '.join(e['V']['tables'])}"
                            f" ; opérations : {', '.join(e['O'])}" for e in batch)
        prompt = EXAMPLE_PROMPT.format(rules=rules_text, items=items, ids=", ".join(e["id"] for e in batch))

        def ask():
            msgs = [{"role": "user", "content": prompt}]
            for _ in range(3):                              # reject answers that do not match the request
                res, rep = llm.chat_json(msgs, purpose="kb_examples", temperature=0.3, max_tokens=6000,
                                         models=OFFLINE_MODEL, max_wait=600, reasoning_effort="medium")
                problems = _check_examples(res, batch)
                if not problems:
                    return res
                msgs = msgs + [{"role": "assistant", "content": rep.text},
                               {"role": "user", "content": f"Réponse incomplète ou incorrecte pour : {problems}. "
                                                           f"Recommence pour les identifiants {[e['id'] for e in batch]}."}]
            raise llm.LLMError(f"examples batch {i}: {problems}")
        res = cached_llm(cache, f"examples_b{EX_BATCH}_{i}", prompt, ask)
        out.update(res["examples"])
    return out


def validate_examples(admin, api, examples) -> list[dict]:
    res = []
    for e in examples:
        raw = [[_jsonable(v) for v in r] for r in admin.execute(e["sql"]).fetchall()]
        sec = run_as_user(api, HR_ADMIN_ID, "hr_admin", e["sql"], max_rows=10000)
        key = lambda rows: sorted(json.dumps(r, sort_keys=True, default=str) for r in rows)
        same = sec.error is None and key(sec.rows) == key(raw)
        res.append({"id": e["id"], "rows": len(raw), "ok": same, "error": sec.error})
    return res


# ============================================================================ 5. domain instructions
# Tables each seed rule applies to (curated: 16 rules; the keyword heuristic is only used for learned rules).
RULE_TABLES = {"R1": ["employees"], "R2": ["employees"], "R3": ["employees"], "R4": ["salaries"],
               "R5": ["employees", "salaries"], "R6": ["job_positions", "salary_grid"], "R7": ["employees"],
               "R8": ["employees"], "R9": ["leave_balances"], "R10": ["leave_requests"],
               "R11": ["training_enrollments"], "R12": ["employees"], "R13": ["job_postings"],
               "R14": ["employees", "salaries"], "R15": ["departments", "employees"], "R16": ["departments"]}


def parse_rules(tables) -> list[dict]:
    text = (SEED / "business_rules.md").read_text(encoding="utf-8")
    owners = defaultdict(set)                              # column name -> tables having it
    for n, t in tables.items():
        for c in t["columns"]:
            owners[c["name"]].add(n)
    rules = []
    for m in re.finditer(r"^- (R\d+) (?:\*\*(.+?)\*\*:?|([^:]+):) ?(.+)$", text, re.M):
        rid, title_b, title_p, body = m.groups()
        title = title_b or title_p
        hints = re.findall(r"`([^`]+)`", body)
        words = set(re.findall(r"[a-z_]+", " ".join(hints) + " " + body.lower()))
        tbls = RULE_TABLES.get(rid) or sorted({w for w in words if w in tables} |   # unambiguous column names
                                              {next(iter(owners[w])) for w in words if len(owners.get(w, ())) == 1})
        rules.append({"rule_id": rid, "title": title.strip(), "body": body.strip(), "sql_hint": " ; ".join(hints) or None,
                      "tables": tbls, "keywords": [k.strip().lower() for k in re.split(r"/|,", title) if k.strip()]})
    return rules


SEED_GLOSSARY = [
    ("salarié actif", "Salarié toujours en poste (règle R1).", "termination_date IS NULL", "fr"),
    ("effectif", "Nombre de salariés actifs (R1) ; à une date D : R2.", "termination_date IS NULL", "fr"),
    ("headcount", "Number of active employees (R1).", "termination_date IS NULL", "en"),
    ("etp", "Équivalent temps plein : somme des fte des salariés actifs (R3).", "SUM(fte) ... termination_date IS NULL", "fr"),
    ("fte", "Full-time equivalent: sum of fte over active employees (R3).", "SUM(fte) ... termination_date IS NULL", "en"),
    ("salaire actuel", "Dernière ligne de salaries avec effective_date <= '2026-12-01' (R4).",
     "effective_date = (SELECT MAX(effective_date) ... <= '2026-12-01')", "fr"),
    ("cadre", "Grades G5 à G8 (R6).", "salary_grid.status_label = 'Cadre' / grade IN ('G5','G6','G7','G8')", "fr"),
    ("executive", "Cadre: grades G5 to G8 (R6).", "grade IN ('G5','G6','G7','G8')", "en"),
    ("non-cadre", "Grades G1 à G4 (R6).", "grade IN ('G1','G2','G3','G4')", "fr"),
    ("ancienneté", "Durée entre hire_date et la date de référence 2026-12-01 (R7).", "DATE '2026-12-01' - hire_date", "fr"),
    ("seniority", "Time between hire_date and the reference date 2026-12-01 (R7).", "DATE '2026-12-01' - hire_date", "en"),
    ("turnover", "Départs de l'année / effectif au 1er janvier × 100 (R8).", None, "fr"),
    ("solde de congés", "accrued_days + carried_over_days - taken_days (R9).", "leave_balances", "fr"),
    ("arrêt maladie", "Congés de type MAL approuvés (R10).", "leave_type_code = 'MAL' AND status = 'approved'", "fr"),
    ("absentéisme", "Jours d'arrêt maladie approuvés (R10).", "leave_type_code = 'MAL' AND status = 'approved'", "fr"),
    ("cp", "Congés payés.", "leave_type_code = 'CP'", "fr"),
    ("rtt", "Réduction du temps de travail.", "leave_type_code = 'RTT'", "fr"),
    ("congé sans solde", "Congé non payé.", "leave_type_code = 'SS'", "fr"),
    ("mon équipe", "Subordonnés directs actifs de l'utilisateur (R12).", "manager_id = <user> AND termination_date IS NULL", "fr"),
    ("my team", "Active direct reports of the user (R12).", "manager_id = <user> AND termination_date IS NULL", "en"),
    ("n+1", "Manager direct.", "employees.manager_id", "fr"),
    ("time to fill", "close_date - open_date en jours pour les postes pourvus (R13).", "status = 'filled'", "en"),
    ("délai de recrutement", "close_date - open_date en jours pour les postes pourvus (R13).", "status = 'filled'", "fr"),
    ("écart salarial femmes-hommes", "(moyenne H - moyenne F) / moyenne H × 100, CDI/CDD actifs (R14).", None, "fr"),
    ("gender pay gap", "(avg men - avg women) / avg men × 100, active CDI/CDD only (R14).", None, "en"),
    ("codir", "Le directeur général et les responsables de département (R15).", "departments.head_employee_id", "fr"),
    ("la data", "Département DATA (Data & IA) (R16).", "departments.code = 'DATA'", "fr"),
    ("l'it", "Département ENG (Ingénierie Logicielle) (R16).", "departments.code = 'ENG'", "fr"),
    ("la tech", "Département ENG (R16).", "departments.code = 'ENG'", "fr"),
    ("les sales", "Département SALES (Commercial) (R16).", "departments.code = 'SALES'", "fr"),
    ("le support", "Département SUP (Support Client) (R16).", "departments.code = 'SUP'", "fr"),
    ("aujourd'hui", "Date de référence : 2026-12-01 ; « cette année » = 2026, « l'an dernier » = 2025.", "DATE '2026-12-01'", "fr"),
]


def entity_table_map(examples, table_docs):
    w = defaultdict(float)
    for e in examples:
        main = e["V"]["tables"][0] if e["V"]["tables"] else None
        try:
            main = sqlglot.parse_one(e["sql"], read="postgres").find(exp.Select).args["from"].this.name
        except Exception:
            pass
        for ent in e.get("E", []):
            for t in e["V"]["tables"]:
                w[(norm_entity(ent), t, "major" if t == main else "minor")] += 1.0
    for t, d in table_docs.items():
        for ent in d["strong_entities"]:
            w[(ent, t, "major")] += d["entity_votes"][ent] / N_VOTES
    best = {}
    for (ent, t, kind), weight in w.items():                 # one row per (entity, table): keep major if any
        k = (ent, t)
        if k not in best or (kind == "major" and best[k][0] == "minor"):
            best[k] = (kind, weight)
        else:
            best[k] = (best[k][0], best[k][1] + weight)
    return [(e, kind, t, round(wt, 2)) for (e, t), (kind, wt) in best.items()]


# ============================================================================ 7. thresholds
def similarity_stats(examples, vecs):
    """Intra-group: pairs of variants of the same example (question + paraphrases).
    Inter-group: pairs of variants of different examples."""
    groups = [(e["id"], vecs[e["id"]]["variants"]) for e in examples]
    intra, inter = [], []
    for (ia, va), (ib, vb) in itertools.combinations_with_replacement(groups, 2):
        sims = va @ vb.T
        if ia == ib:
            intra += [float(sims[i, j]) for i in range(len(va)) for j in range(i + 1, len(va))]
        else:
            inter += sims.ravel().astype(float).tolist()
    # leave-one-out: each variant is a query against all other entries of the knowledge base
    keys, mats = [], []
    for e in examples:
        for kind, m in vecs[e["id"]].items():
            if kind == "variants":
                continue
            for i, v in enumerate(m):
                keys.append((e["id"], kind, i)); mats.append(v)
    allm = np.vstack(mats)
    hit, n = 0, 0
    for e in examples:
        for i, v in enumerate(vecs[e["id"]]["variants"]):
            s = allm @ v
            for j, k in enumerate(keys):
                if k[0] == e["id"] and k[1] in ("question", "paraphrase") and np.allclose(allm[j], v):
                    s[j] = -1                                   # remove the query itself
            hit += keys[int(np.argmax(s))][0] == e["id"]; n += 1
    pct = lambda xs, p: float(np.percentile(xs, p))
    hist = lambda xs: np.histogram(xs, bins=np.linspace(0, 1, 21))[0].tolist()
    return {"intra": {"n": len(intra), "mean": round(statistics.mean(intra), 4), "p01": round(pct(intra, 1), 4),
                      "p05": round(pct(intra, 5), 4), "median": round(pct(intra, 50), 4), "hist": hist(intra)},
            "inter": {"n": len(inter), "mean": round(statistics.mean(inter), 4), "median": round(pct(inter, 50), 4),
                      "p95": round(pct(inter, 95), 4), "p99": round(pct(inter, 99), 4), "max": round(max(inter), 4),
                      "hist": hist(inter)},
            "hist_bins": np.linspace(0, 1, 21).round(2).tolist(),
            "leave_one_out_top1": round(hit / n, 4), "leave_one_out_n": n}


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--admin-url", default=db_url("admin"),
                    help="read access to the raw tables (sample values, validation reference)")
    ap.add_argument("--api-url", default=db_url("api"))
    ap.add_argument("--ingest-url", default=db_url("ingest"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    cache = _load_cache()
    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"), "llm_models": llm.DEFAULT_CHAIN,
              "embedding_model": embedder.EMBED_MODEL}

    with psycopg.connect(a.admin_url, autocommit=True) as admin, psycopg.connect(a.api_url) as api:
        # 1. table documentation
        tables = parse_dictionary()
        add_keys_and_samples(admin, tables)
        rules = parse_rules(tables)
        rules_text = "\n".join(f"{r['rule_id']} {r['title']} : {r['body']}" for r in rules)
        docs = llm_table_docs(cache, tables, rules_text)
        print(f"[1] table docs: {len(docs)}/{len(tables)} tables documented")

        # 2. entity voting
        votes, stability = llm_entity_votes(cache, tables)
        table_docs = {}
        for n, t in tables.items():
            d = docs.get(n, {})
            strong = [e for e, v in votes[n].items() if v >= MIN_VOTES]
            table_docs[n] = {"summary": d.get("summary") or t["summary_raw"], "purpose": d.get("purpose"),
                             "dependencies_thoughts": d.get("dependencies_thoughts"),
                             "category": d.get("category") if d.get("category") in CATEGORIES else None,
                             "keys": t["keys"], "connected_tables": t["connected_tables"], "columns": t["columns"],
                             "entities": list(votes[n]), "strong_entities": strong, "entity_votes": votes[n],
                             "raw_doc": t["raw_doc"]}
        union = sum(s["union"] for s in stability.values()); strong_n = sum(s["strong"] for s in stability.values())
        report["entity_voting"] = {"n_votes": N_VOTES, "min_votes": MIN_VOTES, "entities_union": union,
                                   "entities_strong": strong_n, "strong_share": round(strong_n / union, 4),
                                   "mean_pairwise_jaccard": round(statistics.mean(s["mean_pairwise_jaccard"]
                                                                                  for s in stability.values()), 4),
                                   "per_table": stability}
        print(f"[2] entities: {strong_n} strong / {union} proposed ({strong_n / union:.0%}), "
              f"mean pairwise Jaccard {report['entity_voting']['mean_pairwise_jaccard']}")

        # 3. examples
        examples = []
        for i, line in enumerate((SEED / "examples.jsonl").read_text(encoding="utf-8").splitlines(), 1):
            if line.strip():
                e = json.loads(line)
                e["id"] = f"EX{i:02d}"
                e["V"], e["O"] = analyse_sql(e["sql"])
                e["min_role"] = min_role(e["V"]["tables"])
                examples.append(e)
        dec = llm_examples(cache, examples, rules_text)
        for e in examples:
            d = dec.get(e["id"], {})
            e.update(N=d.get("normalized_question"), E=[norm_entity(x) for x in d.get("entities", [])],
                     M=d.get("main_clause"), details=d.get("details"), paraphrases=d.get("paraphrases", []))
        n_par = sum(len(e["paraphrases"]) for e in examples)
        print(f"[3] examples: {len(examples)} decomposed, {n_par} paraphrases "
              f"({n_par / len(examples):.1f}/example), missing N: {sum(not e['N'] for e in examples)}")

        # 4. validation through the secure views
        val = validate_examples(admin, api, examples)
        report["examples"] = {"n": len(examples), "paraphrases": n_par, "validation": val,
                              "valid": sum(v["ok"] for v in val),
                              "min_role": dict(Counter(e["min_role"] for e in examples)),
                              "operations": dict(Counter(o for e in examples for o in e["O"]).most_common())}
        print(f"[4] validation: {report['examples']['valid']}/{len(val)} examples give the same result through the secure views")

    # 5-6. write the KB + embeddings
    etm = entity_table_map(examples, table_docs)
    t0 = time.perf_counter()
    td_texts = []
    for n, d in table_docs.items():
        td_texts += [(n, "description", f"{n} : {d['summary']} {d['purpose'] or ''}".strip()),
                     (n, "entities", f"{n} : " + ", ".join(d["strong_entities"])),
                     (n, "connected_tables", f"{n} est reliée à {', '.join(d['connected_tables']) or 'aucune table'}. "
                                             f"{d['dependencies_thoughts'] or ''}".strip()),
                     (n, "name", n.replace("_", " "))]
    td_vecs = embedder.embed([t for *_, t in td_texts], kind="passage")
    ex_texts, vecs = [], {}
    for e in examples:
        items = [("question", 0, e["question"]), ("normalized", 0, e["N"] or e["question"]),
                 ("normalized_main", 0, f"{e['N'] or e['question']} — {e['M'] or ''}")]
        items += [("paraphrase", i, p) for i, p in enumerate(e["paraphrases"])]
        ex_texts += [(e["id"], k, i, t) for k, i, t in items]
    ex_vecs = embedder.embed([t for *_, t in ex_texts], kind="query")
    for (eid, kind, i, _), v in zip(ex_texts, ex_vecs):
        vecs.setdefault(eid, {}).setdefault(kind, []).append(v)
    for eid, d in vecs.items():
        for k in list(d):
            d[k] = np.vstack(d[k])
        d["variants"] = np.vstack([d["question"], d.get("paraphrase", np.empty((0, d["question"].shape[1])))])
    print(f"[6] embeddings: {len(td_texts)} table-doc + {len(ex_texts)} example vectors in {time.perf_counter() - t0:.1f}s")

    sims = similarity_stats(examples, vecs)
    thresholds = {"reuse_p99_inter": sims["inter"]["p99"], "fewshot_p95_inter": sims["inter"]["p95"],
                  "intra_p01": sims["intra"]["p01"]}
    report["similarity"] = sims
    report["thresholds"] = thresholds
    print(f"[7] intra mean {sims['intra']['mean']} (P01 {sims['intra']['p01']}) | inter mean {sims['inter']['mean']} "
          f"(P95 {sims['inter']['p95']}, P99 {sims['inter']['p99']}) | leave-one-out top-1 {sims['leave_one_out_top1']}")

    with psycopg.connect(a.ingest_url) as conn, conn.transaction():
        register_vector(conn)
        conn.execute("DELETE FROM kb.table_docs")
        conn.execute("DELETE FROM kb.examples WHERE origin = 'seed'")
        conn.execute("DELETE FROM kb.business_rules WHERE origin = 'seed'")
        conn.execute("DELETE FROM kb.glossary WHERE origin = 'seed'")
        conn.execute("DELETE FROM kb.entity_table_map WHERE origin = 'seed'")
        conn.execute("DELETE FROM kb.thresholds WHERE model = %s", (embedder.EMBED_TAG,))
        for n, d in table_docs.items():
            conn.execute("""INSERT INTO kb.table_docs (table_name, summary, purpose, dependencies_thoughts, keys,
                            connected_tables, columns, entities, strong_entities, entity_votes, category, raw_doc)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)""",
                         (n, d["summary"], d["purpose"], d["dependencies_thoughts"], json.dumps(d["keys"]),
                          d["connected_tables"], json.dumps(d["columns"], ensure_ascii=False), d["entities"],
                          d["strong_entities"], json.dumps(d["entity_votes"], ensure_ascii=False), d["category"],
                          d["raw_doc"]))
        for (n, kind, text), v in zip(td_texts, td_vecs):
            conn.execute("""INSERT INTO kb.table_doc_embeddings (table_name, kind, model, content, embedding)
                            VALUES (%s,%s,%s,%s,%s)""", (n, kind, embedder.EMBED_TAG, text, v))
        ids = {}
        for e in examples:
            ids[e["id"]] = conn.execute("""INSERT INTO kb.examples (question, sql, normalized_question, entities,
                            main_clause, details, data_sources, operations, paraphrases, min_role, origin, status)
                            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'seed','active') RETURNING example_id""",
                                        (e["question"], e["sql"], e["N"], e["E"], e["M"], e["details"],
                                         json.dumps(e["V"]), e["O"], e["paraphrases"], e["min_role"])).fetchone()[0]
        for (eid, kind, i, text), v in zip(ex_texts, ex_vecs):
            conn.execute("""INSERT INTO kb.example_embeddings (example_id, kind, idx, model, content, embedding)
                            VALUES (%s,%s,%s,%s,%s,%s)""", (ids[eid], kind, i, embedder.EMBED_TAG, text, v))
        for r in rules:
            conn.execute("""INSERT INTO kb.business_rules (rule_id, title, body, sql_hint, tables, keywords, origin)
                            VALUES (%s,%s,%s,%s,%s,%s,'seed')""",
                         (r["rule_id"], r["title"], r["body"], r["sql_hint"], r["tables"], r["keywords"]))
        for term, definition, hint, lang in SEED_GLOSSARY:
            conn.execute("""INSERT INTO kb.glossary (term, definition, sql_hint, lang, origin) VALUES (%s,%s,%s,%s,'seed')
                            ON CONFLICT (term) DO NOTHING""", (term, definition, hint, lang))
        for ent, kind, t, wt in etm:
            conn.execute("""INSERT INTO kb.entity_table_map (entity, kind, table_name, weight, origin)
                            VALUES (%s,%s,%s,%s,'seed')""", (ent, kind, t, wt))
        for name, value in thresholds.items():
            conn.execute("INSERT INTO kb.thresholds (name, model, value, details) VALUES (%s,%s,%s,%s)",
                         (name, embedder.EMBED_TAG, value, json.dumps(sims)))
    report["counts"] = {"table_docs": len(table_docs), "table_doc_embeddings": len(td_texts),
                        "examples": len(examples), "example_embeddings": len(ex_texts), "business_rules": len(rules),
                        "glossary": len(SEED_GLOSSARY), "entity_table_map": len(etm)}
    calls = [json.loads(l) for l in (SOL / "logs" / "llm_calls.jsonl").read_text(encoding="utf-8").splitlines()
             if '"kb_' in l] if (SOL / "logs" / "llm_calls.jsonl").exists() else []
    report["llm_usage"] = {"calls": len(calls), "prompt_tokens": sum(c["prompt_tokens"] for c in calls),
                           "completion_tokens": sum(c["completion_tokens"] for c in calls),
                           "models": dict(Counter(c["model"] for c in calls))}
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print("[5] written:", report["counts"])
    print("report ->", REPORT.relative_to(SOL))


if __name__ == "__main__":
    main()
