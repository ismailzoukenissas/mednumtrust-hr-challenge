"""Data minimisation before any call to the external LLM provider.

The LLM never needs to know WHO is asking, only the facts that change the answer:
  * profile  → contract, work mode, FTE, grade, department, site, seniority — no name, no employee
               code, no exact hire date (seniority is computed locally);
  * history  → previous questions + a short, masked summary of previous answers; answers built from
               HRIS rows (including SQL fallbacks) are replaced by "N rows" — SQL results stay local. Names mentioned in prose and work e-mails may remain.
  * supported formats → personal e-mail addresses, phone numbers, IBAN and social-security numbers.
"""
from __future__ import annotations

import re

PROFILE_FIELDS = ("contract_type", "work_mode", "fte", "position", "grade", "is_manager", "department", "site",
                  "city", "anciennete_annees", "anciennete_au_2026-12-01", "anciennete_au_2026-01-01",
                  "anciennete_au_2026-12-31")

_MASKS = [
    (re.compile(r"\b[\w.+-]+@(?!mednumtrust\.(?:com|fr)\b)[\w-]+(\.[\w-]+)+\b", re.I), "[email]"),   # work e-mails = directory
    (re.compile(r"(?<!\d)(?:\+216|00216)(?:[\s.-]?\d){8}(?!\d)"), "[téléphone]"),
    (re.compile(r"\bTN\d{2}(?:\s?\d{4}){5}\b", re.I), "[iban]"),
    (re.compile(r"\bFR\d{2}(?:\s?[0-9A-Z]{4}){5}\s?[0-9A-Z]{1,3}\b", re.I), "[iban]"),
    (re.compile(r"\b[12]\s?\d{2}\s?(0[1-9]|1[0-2])\s?(\d{2}|2[AB])\s?\d{3}\s?\d{3}(\s?\d{2})?\b"), "[nir]"),
    (re.compile(r"(?<!\d)(?:\+33\s?|0)[1-9](?:[\s.-]?\d{2}){4}(?!\d)"), "[téléphone]"),
]


def mask(text: str) -> str:
    for rx, repl in _MASKS:
        text = rx.sub(repl, text or "")
    return text


def minimal_profile(profile: dict | None) -> dict | None:
    if not profile:
        return None
    return {k: profile[k] for k in PROFILE_FIELDS if profile.get(k) is not None}


def history_for_llm(history: list[dict], max_chars: int = 200) -> list[dict]:
    out = []
    for h in history:
        if h.get("route") == "sql" or h.get("has_sql"):
            n = max(0, sum(l.startswith("|") for l in (h.get("answer") or "").splitlines()) - 2) or None
            ans = f"(résultat de requête SIRH{f', {n} lignes' if n else ''} — contenu non transmis)"
        else:
            ans = mask(h.get("answer") or "")[:max_chars]
        out.append({"route": h.get("route"), "question": mask(h.get("question") or ""), "answer": ans})
    return out
