"""Turn document tables into SQL tables (docs.expense_caps, docs.leave_entitlements,
docs.telework_rules, docs.mutuelle_rates).

Tables are recognised by their HEADER (not by file name), so a new version of a document with
the same table layout is picked up automatically. Every row keeps its source_id + locator, so an
answer computed in SQL can still be cited.
"""
from __future__ import annotations

import re
import unicodedata

from .blocks import Block

_NUM = re.compile(r"(\d[\d\s\u202f\u00a0]*(?:[.,]\d+)?)")


def _plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())


def _amount(cell: str):
    """'160 €' → (160.0, 'EUR'); '45 TND' → (45.0, 'TND'); 'Sur justificatif' → (None, None)."""
    m = re.search(r"(\d[\d\s\u202f\u00a0]*(?:[.,]\d+)?)\s*(€|EUR|TND)", cell or "", re.I)
    if not m:                                   # "après 21h" is a condition, not an amount
        return None, None
    value = float(re.sub(r"[\s\u202f\u00a0]", "", m.group(1)).replace(",", "."))
    return value, ("TND" if m.group(2).upper() == "TND" else "EUR")


def _number(cell: str):
    """Plain number for counts of days ('5', '1 jour', '5 (7 pour …)')."""
    m = _NUM.search(cell or "")
    return float(re.sub(r"[\s\u202f\u00a0]", "", m.group(1)).replace(",", ".")) if m else None


def expense_caps(block: Block, source_id: str, locator: str) -> list[dict]:
    head = [_plain(c) for c in block.table[0]]
    if not (head and head[0].startswith("poste") and "paris" in head):
        return []
    out = []
    for row in block.table[1:]:
        prev = None
        for col, cell in zip(block.table[0][1:], row[1:]):
            if _plain(cell) == "idem" and prev is not None:
                cell = prev
            prev = cell
            amount, cur = _amount(cell)
            out.append({"item": row[0], "location": col, "amount": amount, "currency": cur,
                        "condition": None if amount is not None else cell,
                        "source_id": source_id, "locator": locator})
    return out


def leave_entitlements(block: Block, source_id: str, locator: str, scope: str = "France") -> list[dict]:
    head = [_plain(c) for c in block.table[0]]
    out = []
    if head and head[0].startswith("evenement"):
        unit = "jours ouvrés" if "ouvre" in head[1] else head[1]
        for row in block.table[1:]:
            days = _number(row[1])
            extra = re.sub(r"^\s*\d+(?:[.,]\d+)?\s*", "", row[1]).strip(" ()") or None
            cond = "; ".join(x for x in (extra, f"Justificatif : {row[2]}" if len(row) > 2 and row[2] else None) if x)
            out.append({"event": row[0], "days": days, "unit": unit, "scope": scope, "condition": cond or None,
                        "source_id": source_id, "locator": locator})
    elif head and head[0].startswith("anciennete"):
        for row in block.table[1:]:
            days = _number(row[1])
            out.append({"event": f"Ancienneté : {row[0]}", "days": days, "unit": "jours supplémentaires / an",
                        "scope": scope, "condition": "ancienneté au 1er janvier de l'année",
                        "source_id": source_id, "locator": locator})
    return out


# Policy row label → values of job_positions.job_family (documented mapping, checked by hand).
TELEWORK_FAMILY_MAP = {
    "ingenierie, data, produit": ["Ingénierie", "Data", "Produit"],
    "securite & conformite": ["Sécurité"],
    "support client": ["Support"],
    "commercial": ["Commercial"],
    "fonctions support (rh, finance, juridique, direction)": ["RH", "Finance", "Juridique", "Direction", "Support fonctions"],
    "stagiaires et alternants": ["Stage", "Alternance"],
}


def telework_rules(block: Block, source_id: str, locator: str) -> list[dict]:
    head = [_plain(c) for c in block.table[0]]
    if not (head and head[0].startswith("famille de metiers")):
        return []
    out = []
    for row in block.table[1:]:
        days = _number(row[1])
        for fam in TELEWORK_FAMILY_MAP.get(_plain(row[0]), []):
            out.append({"job_family": fam, "family_group": row[0], "max_days_per_week": int(days) if days is not None else None,
                        "remark": None if row[2] in ("—", "-", "") else row[2],
                        "source_id": source_id, "locator": locator})
    return out


def mutuelle_rates(block: Block, source_id: str, locator: str, method: str) -> list[dict]:
    """Rows whose first cell is a formula name (Isolé / Duo / Famille); columns found by header words."""
    head = [_plain(c) for c in block.table[0]]
    out = []

    def col(*words):
        for i, h in enumerate(head):
            if any(w in h for w in words):
                return i
        return None

    # "salaire" too: the VLM read the header "Part salarie" as "Part salaire"
    i_total, i_emp, i_er = col("total", "cotisation", "mensuel"), col("salari", "salaire"), col("employeur", "patron")
    for row in block.table[1:]:
        name = _plain(row[0])
        formula = next((f for f in ("Isolé", "Duo", "Famille") if _plain(f) in name), None)
        if not formula:
            continue
        # the currency is usually in the column header, not in the cell → plain number
        get = lambda i: _number(row[i]) if i is not None and i < len(row) else None  # noqa: E731
        total, emp = get(i_total), get(i_emp)
        er_cell = row[i_er] if i_er is not None and i_er < len(row) else ""
        if "%" in er_cell:            # "Part employeur: 60 %" is a rate, not an amount
            er = round(total - emp, 2) if total is not None and emp is not None else None
        else:
            er = get(i_er)
        out.append({"formula": formula, "monthly_total": total, "employee_share": emp,
                    "employer_share": er, "currency": "EUR", "method": method,
                    "source_id": source_id, "locator": locator})
    return out
