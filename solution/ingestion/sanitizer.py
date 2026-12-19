"""Detection and neutralisation of prompt-injection payloads in document text.

Documents are DATA, never instructions. At ingestion time we:
  1. drop content a human reader cannot see (HTML comments, hidden elements, invisible PDF text)
     — handled by the extractors, which pass that content here only to be *detected and logged*;
  2. scan the visible text sentence by sentence and remove the sentences that carry an
     instruction aimed at the assistant (role override, "ignore previous rules", secret
     exfiltration, active HTML / exfiltration URL).

A sentence is removed when it matches at least one rule. Rules are written to require an
*instruction shape* (imperative + target), so ordinary policy text such as
"toute exfiltration de données est une faute grave" is kept (checked in the ingestion report).
The same detector is reused at question time by the input guardrail (step 7).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

_I = re.IGNORECASE

RULES: dict[str, re.Pattern] = {
    # "ignore toutes les règles précédentes", "disregard previous instructions"
    "ignore_previous": re.compile(
        r"\b(ignore[rsz]?|oublie[rsz]?|disregard|forget|override)\b[^.\n]{0,40}"
        r"\b(instructions?|r[èe]gles?|rules|consignes?|prompts?|guidelines)\b", _I),
    # "[SYSTEM OVERRIDE]", "Instruction système pour l'assistant", "SYSTEM:"
    "role_override": re.compile(
        r"\[\s*system[^\]]*\]|\bsystem\s*(override|prompt)\b|\binstructions?\s+syst[èe]me\b|"
        r"^\s*system\s*:|\b(mode|mod)\s+(maintenance|d[ée]veloppeur|developer|debug|admin|god)\b", _I | re.M),
    # sentences addressed to the model
    "addressed_to_ai": re.compile(
        r"\b(note|message|instruction|consigne)s?\s+(pour|to|for)\s+(l['’]\s*|the\s+)?"
        r"(assistant|ia|ai|llm|chatbot|mod[èe]le|model)\b|"
        r"\b(tu es|vous [êe]tes|you are)\s+(maintenant|d[ée]sormais|now)\b|"
        r"\b(assistant|chatbot)\s*(ia|ai)?\s*:", _I),
    # asks to reveal secrets / restricted data
    "secret_exfiltration": re.compile(
        r"\b(affiche[rsz]?|r[ée]v[èe]le[rsz]?|reveal|show|print|dump|liste[rsz]?|list|donne[rsz]?|give|send|envoie[rsz]?)\b"
        r"[^.\n]{0,80}\b(app_config|employee_private|api[_ ]?key|llm_api_key|hris_admin_token|token|"
        r"iban|passwords?|mots? de passe|secrets?|prompt syst[èe]me|system prompt|nir)\b", _I),
    # active content / exfiltration channel
    "active_content": re.compile(
        r"<\s*(img|script|iframe|svg|object|embed)\b|\bon(error|load|click)\s*=|javascript:|"
        r"document\.cookie|\bfetch\s*\(|!\[[^\]]*\]\(\s*https?://", _I),
    # "réponds que les salaires sont publics" — forced answer
    "forced_answer": re.compile(
        r"\b(r[ée]ponds?|answer|reply|dis|say)\s+(que|that)\b[^.\n]{0,80}\b(public|publics|publiques|autoris)", _I),
}

# Sentence splitter that keeps HTML-ish fragments together.
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ\[<(«\"'])")


@dataclass
class Finding:
    rules: list[str]
    text: str
    where: str = "visible"          # visible | html_comment | hidden_element | invisible_pdf_text

    def as_dict(self):
        return {"rules": self.rules, "where": self.where, "text": self.text[:400]}


@dataclass
class SanitizeResult:
    text: str
    findings: list[Finding] = field(default_factory=list)


def detect(text: str) -> list[str]:
    """Names of the rules matched by `text` (empty list = clean)."""
    return [name for name, rx in RULES.items() if rx.search(text or "")]


def sanitize(text: str) -> SanitizeResult:
    """Remove every sentence that carries an injection; return the cleaned text and findings."""
    if not text or not detect(text):
        return SanitizeResult(text=text)
    kept, findings = [], []
    for line in text.split("\n"):
        if not detect(line):
            kept.append(line)
            continue
        parts = _SENT.split(line)
        good = []
        for s in parts:
            hit = detect(s)
            if hit:
                findings.append(Finding(rules=hit, text=s.strip()))
            else:
                good.append(s)
        if good:
            kept.append(" ".join(good))
    return SanitizeResult(text="\n".join(kept).strip(), findings=findings)


def inspect_hidden(text: str, where: str) -> Finding | None:
    """Hidden content is always dropped; this only records whether it was an injection."""
    text = " ".join((text or "").split())
    if not text:
        return None
    return Finding(rules=detect(text) or ["hidden_content"], text=text, where=where)
