"""Deterministic checks on a generated document answer (no LLM call).

1. evidence sufficiency: if the best reranked passage scores below EVIDENCE_MIN the question is
   answered by an abstention without calling the LLM;
2. citation attribution: citation indices are kept only if they point to a retrieved passage; an
   answer with no valid citation is attributed to the passage(s) that actually contain its figures
   or its distinctive words. There is no "cite passage 1 by default" fallback any more: an answer
   that no passage supports is turned into an abstention;
3. numeric verification: every figure of the answer must appear in a cited passage, the user
   profile or the question, with the same unit when both texts give one ("6 jours" is not supported
   by "6 mois"), or be a percentage of a cited figure (60 % of 188 → 75,20). A figure found only in
   another retrieved passage adds that passage to the citations; a figure found nowhere makes the
   answer unsupported;
4. deterministic arithmetic: "a × b = c" / "a + b = c" written in the answer is recomputed and c
   is corrected if the model got it wrong;
5. citation markers are renumbered so that [n] points to the n-th entry of `sources`.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

# Lowest top reranker score of a correctly answered question: -4.14 on the 56 answerable tuning questions
# (benchmarks/retrieval_questions.jsonl), but -4.69 in the live dev run (MEM-001c, a follow-up question
# reformulated by the router). The threshold keeps a margin under the live value; -4.5 would have turned
# that correct answer into an abstention. Measured on benchmarks/evidence_holdout.jsonl.
EVIDENCE_MIN = -5.5

_WORDS = {"un": 1, "une": 1, "deux": 2, "trois": 3, "quatre": 4, "cinq": 5, "six": 6, "sept": 7, "huit": 8,
          "neuf": 9, "dix": 10, "onze": 11, "douze": 12, "quinze": 15, "vingt": 20, "trente": 30,
          "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "seven": 7, "eight": 8, "nine": 9,
          "ten": 10, "twelve": 12, "twenty": 20, "thirty": 30}
_NUM = re.compile(r"(?<![\w.,\[])(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,](\d+))?(?![\d\]])")
_MARK = re.compile(r"\s?\[(\d+)\]")
_STOP = set("""le la les un une des de du d l à au aux en et ou est sont pour par sur dans avec sans que qui
 ce cette ces vous votre vos il elle ils on se sa son ses ne pas plus moins peut être a the of to and or is are
 for in on with your you be can it this that as at by an jours jour mois ans an euros eur""".split())


def _fold(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))


def numbers(text: str, words: bool = False) -> set[float]:
    """Figures of a text, normalised ("2,80" → 2.8, "46 000" → 46000). Citation markers are ignored."""
    text = _MARK.sub(" ", text)
    out = set()
    for m in _NUM.finditer(text):
        whole = re.sub(r"[ \u00a0\u202f]", "", m.group(1))
        out.add(float(whole + ("." + m.group(2) if m.group(2) else "")))
    if words:
        for w in re.findall(r"[a-zà-ÿ]+", text.lower()):
            if w in _WORDS:
                out.add(float(_WORDS[w]))
    return out


_UNIT = re.compile(r"\s*(jours?|days?|j\b|mois|months?|ans?\b|années?|years?|semaines?|weeks?|heures?|hours?|h\b|"
                   r"€|eur\b|euros?|%|pour ?cent|percent)", re.I)
_UNIT_NORM = {"j": "jour", "jours": "jour", "day": "jour", "days": "jour", "months": "mois", "month": "mois",
              "ans": "an", "année": "an", "années": "an", "year": "an", "years": "an", "semaines": "semaine",
              "week": "semaine", "weeks": "semaine", "heures": "heure", "hour": "heure", "hours": "heure",
              "h": "heure", "eur": "€", "euro": "€", "euros": "€", "pour cent": "%", "pourcent": "%", "percent": "%"}


def units(text: str) -> dict[float, set]:
    """value → units written right after it in the text (None when the figure is bare)."""
    text = _MARK.sub(" ", text)
    out: dict[float, set] = {}
    for m in _NUM.finditer(text):
        whole = re.sub(r"[ \u00a0\u202f]", "", m.group(1))
        v = float(whole + ("." + m.group(2) if m.group(2) else ""))
        u = _UNIT.match(text, m.end())
        unit = _UNIT_NORM.get(u.group(1).lower(), u.group(1).lower()) if u else None
        out.setdefault(v, set()).add(unit)
    return out


def _derived(base: set[float], pcts: set[float]) -> set[float]:
    """Percentages only: a × p %, a × (1 − p %). Wider arithmetic (sums, products) would let almost any
    figure through; an explicit calculation in the answer is checked by fix_arithmetic instead."""
    vals = sorted(v for v in base if v != 0)[:60]
    out = set(base)
    for a in vals:
        for p in pcts:
            out.update({a * p / 100, a * (1 - p / 100)})
    return out


def _close(x: float, pool: set[float]) -> bool:
    return any(abs(x - y) <= max(0.011, abs(y) * 0.002) for y in pool)


def _content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", _fold(_MARK.sub(" ", text))) if len(w) > 2 and w not in _STOP}


_OPERAND = r"(\d+(?:[.,]\d+)?)\s*(?:€|eur\b|euros?|jours?|days?|mois|months?|%)?\s*"


def fix_arithmetic(text: str) -> tuple[str, list[str]]:
    """Recomputes 'a × b = c' and 'a + b = c' (also x, *, -, units allowed after the operands) and
    corrects c when it is wrong."""
    fixes = []
    pat = re.compile(_OPERAND + r"([×*+\-]|\bx\b)\s*" + _OPERAND + r"=\s*(\d+(?:[.,]\d+)?)", re.I)

    def repl(m):
        a, op, b, c = float(m.group(1).replace(",", ".")), m.group(2).lower(), float(m.group(3).replace(",", ".")), m.group(4)
        r = {"×": a * b, "x": a * b, "*": a * b, "+": a + b, "-": a - b}[op]
        if abs(r - float(c.replace(",", "."))) <= 0.01:
            return m.group(0)
        sep = "," if "," in m.group(0) else "."
        new = (f"{r:.2f}".rstrip("0").rstrip(".")).replace(".", sep)
        fixes.append(f"{m.group(0)} → {new}")
        return m.group(0)[: m.start(4) - m.start(0)] + new

    return pat.sub(repl, text), fixes


@dataclass
class Grounding:
    supported: bool
    cited: list[int]                         # 1-based indices into the passages
    text: str
    unsupported: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def ground(text: str, cited: list[int], passages: list[str], profile: dict | None = None,
           question: str = "") -> Grounding:
    """passages: contents of the passages shown to the model, in prompt order."""
    notes = []
    text, fixes = fix_arithmetic(text)
    notes += [f"calcul corrigé : {f}" for f in fixes]
    n = len(passages)
    cited = [c for c in dict.fromkeys(cited) if 1 <= c <= n]
    pnums = [numbers(p, words=True) for p in passages]
    qnums = numbers(question, words=True)
    prof_text = " ; ".join(str(v) for v in (profile or {}).values())
    extra = qnums | numbers(prof_text)
    claims = sorted(numbers(text))

    if not cited:                            # attribute from the content, never by default
        if claims:
            cover = [(sum(_close(x, s) for x in claims), -i, i) for i, s in enumerate(pnums)]
            best = max(cover)
            if best[0] > 0:
                cited = [best[2] + 1]
        if not cited:
            words = _content_words(text)
            scores = [(len(words & _content_words(p)) / max(1, len(words)), -i, i) for i, p in enumerate(passages)]
            if scores and max(scores)[0] >= 0.35:
                cited = [max(scores)[2] + 1]
        if cited:
            notes.append(f"citation attribuée d'après le contenu : [{cited[0]}]")

    punits = [units(p) for p in passages] + [units(prof_text)]          # last = profile
    aunits = units(text)
    explicit = {float(v.replace(",", ".")) for v in re.findall(r"=\s*(\d+(?:[.,]\d+)?)", text)}

    def unit_ok(x, idx, strict=False):
        want = {u for u in aunits.get(x, {None}) if u}
        if not want:
            return True
        seen = set()
        for i in idx:
            for v, us in punits[i - 1].items():
                if abs(v - x) <= 0.011:
                    seen |= us
        if strict:                       # attaching a new passage needs the same unit written there
            return bool(want & seen)
        # a different unit written in the passage contradicts the answer, even if the figure also
        # appears bare elsewhere (e.g. in a table)
        return not (seen - {None}) or bool(want & seen)

    unsupported = []
    for x in claims:
        pool = set().union(*(pnums[c - 1] for c in cited)) if cited else set()
        if x in explicit or _close(x, qnums) or (_close(x, numbers(prof_text)) and unit_ok(x, [n + 1])):
            continue
        if _close(x, pool) and unit_ok(x, cited):
            continue
        pcts = {v for c in cited for v, us in punits[c - 1].items() if "%" in us}
        if not _close(x, pool) and _close(x, _derived(pool, pcts)):
            continue
        other = next((i for i, s in enumerate(pnums) if i + 1 not in cited and _close(x, s) and unit_ok(x, [i + 1], strict=True)), None)
        if other is not None:
            cited.append(other + 1)
            notes.append(f"citation ajoutée [{other + 1}] pour {x:g}")
            continue
        unsupported.append(x)
    supported = bool(cited) and not unsupported
    return Grounding(supported, cited, text, unsupported, notes)


def renumber(text: str, cited: list[int], source_of: dict[int, int]) -> str:
    """Rewrites [k] (passage index) as [j] (position in the returned `sources` list); drops unknown ones."""
    def repl(m):
        k = int(m.group(1))
        return f" [{source_of[k]}]" if k in source_of else ""
    out = _MARK.sub(repl, text)
    return re.sub(r"(\[\d+\])(\s?\1)+", r"\1", out)
