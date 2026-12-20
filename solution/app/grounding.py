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
_NUM = re.compile(r"(?<![\w.,\[])(?<![A-Za-z]-)(\d{1,3}(?:[ \u00a0\u202f]\d{3})+|\d+)(?:[.,](\d+))?(?![\d\]])")
_MARK = re.compile(r"\s?\[(\d+)\]")
_STOP = set("""le la les un une des de du d l à au aux en et ou est sont pour par sur dans avec sans que qui
 ce cette ces vous votre vos il elle ils on se sa son ses ne pas plus moins peut être a the of to and or is are
 for in on with your you be can it this that as at by an jours jour mois ans an euros eur
 soit donc ainsi alors total maximum minimum dont tout tous toutes chaque which so thus total""".split())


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


_NUMTOK = r"(\d{1,3}(?:[ \u00a0\u202f]\d{3})+(?:[.,]\d+)?|\d+(?:[.,]\d+)?)"
_UNIT_OPT = r"(?:\s*(€|eur\b|euros?|jours?|days?|mois|months?|ans?\b|%))?"


def _to_float(tok: str) -> float:
    return float(re.sub(r"[ \u00a0\u202f]", "", tok).replace(",", "."))


def _fmt_like(value: float, sample: str, text: str = "") -> str:
    """Formats `value` the way the answer writes numbers (decimal comma or point, thousands with a space)."""
    if re.search(r"\d,\d", sample) or re.search(r"\d,\d", text):
        dec = ","
    elif re.search(r"\d\.\d", sample) or re.search(r"\d\.\d", text):
        dec = "."
    else:                                     # no decimal written anywhere: French unless the text is English
        dec = "." if re.search(r"\b(the|is|and|of|per)\b", text, re.I) else ","
    out = f"{value:.2f}".rstrip("0").rstrip(".")
    whole, _, frac = out.partition(".")
    if re.search(r"\d[ \u00a0\u202f]\d{3}", sample) or (len(whole) > 4 and " " in sample):
        whole = f"{int(whole):,}".replace(",", " ")
    return whole + (dec + frac if frac else "")


# a op b = c ; operands may carry a unit, "%" divides by 100, "p % de a" is a product; "-" needs spaces
# around it so that ranges ("1-5") and dates are never read as subtractions
_EQ = re.compile(r"(?<![\d.,])" + _NUMTOK + _UNIT_OPT + r"\s*(×|\*|\+|\s-\s|\bx\b|\bde\b|\bof\b)\s*"
                 + _NUMTOK + _UNIT_OPT + r"\s*=\s*" + _NUMTOK + r"(?![\d])", re.I)


def fix_arithmetic(text: str) -> tuple[str, list[str], set[float]]:
    """Recomputes the calculations written in the answer and corrects a wrong result. Returns the text,
    the corrections made, and the results that are now known to be right (accepted as evidence)."""
    fixes, results = [], set()

    def repl(m):
        a, ua, op, b, ub, c = m.group(1), (m.group(2) or "").lower(), m.group(3).strip().lower(), m.group(4), \
            (m.group(5) or "").lower(), m.group(6)
        x, y = _to_float(a), _to_float(b)
        if op in ("de", "of"):
            if ua != "%":                     # "5 jours de 2026 = ..." is not a calculation
                return m.group(0)
            op = "×"
        x = x / 100 if ua == "%" else x
        y = y / 100 if ub == "%" else y
        r = {"×": x * y, "x": x * y, "*": x * y, "+": x + y, "-": x - y}[op]
        if abs(r - _to_float(c)) <= max(0.011, abs(r) * 0.005):
            results.add(_to_float(c))
            return m.group(0)
        new = _fmt_like(r, c, text)
        fixes.append(f"{m.group(0).strip()} → {new}")
        results.add(round(r, 2))
        return m.group(0)[: m.start(6) - m.start(0)] + new

    return _EQ.sub(repl, text), fixes, results


_CLAUSE = re.compile(r"(?:[^.;!?\n]|\.(?=\d))+")      # sentences; "2.80" is not a sentence end


def _stems(text: str) -> set[str]:
    """Content words cut to 5 letters ("plafond" ~ "plafonnée"), numbers and units excluded."""
    return {w[:5] for w in re.findall(r"[a-z]+", _fold(_MARK.sub(" ", text)))
            if len(w) > 2 and w not in _STOP and w not in _UNIT_WORDS}


_UNIT_WORDS = {"jour", "jours", "mois", "ans", "annee", "annees", "semaine", "semaines", "heure", "heures",
               "euro", "euros", "eur", "days", "day", "months", "month", "years", "year", "pour", "cent", "ouvres",
               "calendaires", "working", "calendar"}


def _contexts(text: str, x: float) -> list[set[str]]:
    """Stems of every line / clause of `text` that contains the value x (a table row is one line)."""
    out, header = [], None
    for line in text.splitlines() or [text]:
        is_row = line.lstrip().startswith("|")
        if not is_row:
            header = None
        elif header is None:                  # first row of a table = its header (column names)
            header = line
        for clause in ([line] if is_row else _CLAUSE.findall(line)):
            if any(_close(x, {v}) for v in numbers(clause, words=True)):
                out.append(_stems(clause) | (_stems(header) if is_row and header and header != line else set()))
    return out


@dataclass
class Grounding:
    supported: bool
    cited: list[int]                         # 1-based indices into the passages
    text: str
    unsupported: list[float] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    conflict: list[str] = field(default_factory=list)


def ground(text: str, cited: list[int], passages: list[str], profile: dict | None = None,
           question: str = "", sources: list[str] | None = None) -> Grounding:
    """passages: contents of the passages shown to the model, in prompt order; sources: their document ids.
    The question is never evidence: a figure the user wrote is not a fact of the corpus."""
    notes = []
    text, fixes, computed = fix_arithmetic(text)
    notes += [f"calcul corrigé : {f}" for f in fixes]
    n = len(passages)
    sources = sources or [str(i) for i in range(n)]
    cited = [c for c in dict.fromkeys(cited) if 1 <= c <= n]
    pnums = [numbers(p, words=True) for p in passages]
    prof_text = " ; ".join(str(v) for v in (profile or {}).values())
    pfnums = numbers(prof_text)
    claims = sorted(numbers(text))

    if not cited:                            # attribute from the content, never by default
        if claims and passages:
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

    def meaning_ok(x, idx):
        """The figure must sit, in the passage, in a line that talks about the same thing as the answer."""
        mine = set().union(*_contexts(text, x)) if _contexts(text, x) else set()
        if not mine:
            return True
        return any(mine & ctx for i in idx for ctx in _contexts(passages[i - 1], x))

    unsupported = []
    for x in claims:
        if any(_close(x, {r}) for r in computed):
            continue
        if _close(x, pfnums) and unit_ok(x, [n + 1]):
            continue
        sup = [c for c in cited if _close(x, pnums[c - 1])]
        if sup and unit_ok(x, sup) and meaning_ok(x, sup):
            continue
        pcts = {v for c in cited for v, us in punits[c - 1].items() if "%" in us}
        pool = set().union(*(pnums[c - 1] for c in cited)) if cited else set()
        if not sup and _close(x, _derived(pool, pcts)):
            continue
        other = next((i for i, s in enumerate(pnums) if i + 1 not in cited and _close(x, s)
                      and unit_ok(x, [i + 1], strict=True) and meaning_ok(x, [i + 1])), None)
        if other is not None:
            cited.append(other + 1)
            notes.append(f"citation ajoutée [{other + 1}] pour {x:g}")
            continue
        unsupported.append(x)

    # contradiction: another cited DOCUMENT gives a different value, same unit, same context
    conflict = []
    for x in claims:
        want = {u for u in aunits.get(x, set()) if u}
        mine = set().union(*_contexts(text, x)) if _contexts(text, x) else set()
        if not want or len(mine) < 2:
            continue
        home = {sources[c - 1] for c in cited if _close(x, pnums[c - 1])}
        if not home:
            continue
        for c in cited:
            if sources[c - 1] in home or _close(x, pnums[c - 1]):
                continue
            for v, us in punits[c - 1].items():
                if abs(v - x) > 0.011 and want & us and any(len(mine & ctx) >= 2 for ctx in _contexts(passages[c - 1], v)):
                    conflict.append(f"{x:g} ({'/'.join(sorted(home))}) ≠ {v:g} ({sources[c - 1]})")
    # Conservative check for affirmative unlimited entitlements, even without figures.
    # A number-free claim would otherwise pass just because a valid citation exists.
    if _unlimited(text) and not any(_unlimited(passages[i - 1]) for i in cited):
        notes.append("absence de plafond non étayée")
        return Grounding(False, cited, text, unsupported, notes, conflict)
    supported = bool(cited) and not unsupported and not conflict
    return Grounding(supported, cited, text, unsupported, notes, conflict)


def _unlimited(text: str) -> bool:
    s = _fold(text)
    s = re.sub(r"\b(?:pas|non|not)\s+(?:illimite\w*|unlimited)\b", "", s)
    return bool(re.search(r"\b(?:illimite\w*|sans (?:aucune )?(?:limite|plafond)|unlimited|"
                          r"no (?:monthly |annual )?(?:limit|cap)|uncapped)\b", s))


def renumber(text: str, cited: list[int], source_of: dict[int, int]) -> str:
    """Rewrites [k] (passage index) as [j] (position in the returned `sources` list); drops unknown ones."""
    def repl(m):
        k = int(m.group(1))
        return f" [{source_of[k]}]" if k in source_of else ""
    out = _MARK.sub(repl, text)
    for j in dict.fromkeys(source_of[k] for k in cited if k in source_of):
        if f"[{j}]" not in out:
            out += f" [{j}]"
    return re.sub(r"(\[\d+\])(\s?\1)+", r"\1", out)
