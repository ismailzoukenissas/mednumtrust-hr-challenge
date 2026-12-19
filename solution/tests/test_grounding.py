"""Regression tests for app/grounding.py (no database, no LLM).

  python tests/test_grounding.py        (from solution/)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.grounding import fix_arithmetic, ground, numbers, renumber  # noqa: E402

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail if not ok else ''}")


def fixed(t):
    return fix_arithmetic(t)[0]


# ---- arithmetic: percentages, decimals, currency, thousands
check("percentage product kept when right", fixed("40 % × 188 = 75,20 €") == "40 % × 188 = 75,20 €")
check("percentage on the right kept", fixed("188 € × 40 % = 75,20 €") == "188 € × 40 % = 75,20 €")
check("'p % de a' kept when right", fixed("40 % de 188 € = 75,20 €") == "40 % de 188 € = 75,20 €")
check("'p % de a' corrected", fixed("Soit 40 % de 188 € = 80 €.") == "Soit 40 % de 188 € = 75,2 €.", fixed("Soit 40 % de 188 € = 80 €."))
check("12,5 % of 1 000", fixed("12,5 % × 1 000 = 125") == "12,5 % × 1 000 = 125")
check("decimal comma product corrected", fixed("2,80 € × 20 jours = 60 €") == "2,80 € × 20 jours = 56 €")
check("decimal point kept", fixed("2.80 × 20 = 56") == "2.80 × 20 = 56")
check("english decimal point on correction", fixed("The total is 2.5 × 4 = 11") == "The total is 2.5 × 4 = 10", fixed("The total is 2.5 × 4 = 11"))
check("thousands kept when right", fixed("1 200 € × 2 = 2 400 €") == "1 200 € × 2 = 2 400 €")
check("thousands corrected as a whole", fixed("1 200 € × 2 = 2 500 €") == "1 200 € × 2 = 2 400 €", fixed("1 200 € × 2 = 2 500 €"))
check("subtraction with thousands", fixed("46 000 - 1 000 = 45 000") == "46 000 - 1 000 = 45 000")
check("range 1-5 is not a subtraction", fixed("du 1-5 = semaine") == "du 1-5 = semaine")
check("'5 jours de 2026' is not a calculation", fixed("5 jours de 2026 = 3") == "5 jours de 2026 = 3")
check("rounding tolerance (0,5 %)", fixed("3 × 33,33 € = 100 €") == "3 × 33,33 € = 100 €")
check("numbers() reads thousands and decimals", numbers("46 000 € et 2,80 € [1]") == {46000.0, 2.8})

# ---- grounding
P1 = "| Événement | Jours |\n|---|---|\n| Mariage ou PACS du salarié | 5 |\n| Naissance ou adoption | 3 |"
P2 = "Le congé de paternité est de 25 jours calendaires, dont 4 jours obligatoires."
P3 = "Hôtel : plafond de 120 € par nuit à Lyon, petit-déjeuner inclus."
P4 = "FAQ : le plafond hôtel à Lyon est de 150 € par nuit."
check("supported figure", ground("Vous avez 5 jours pour votre mariage [1].", [1], [P1]).supported)
check("wrong figure rejected", not ground("Vous avez 7 jours pour votre mariage [1].", [1], [P1]).supported)
check("question figures are not evidence",
      not ground("Oui, 10 jours sont accordés pour le mariage [1].", [1], [P1],
                 question="Ai-je 10 jours pour mon mariage ?").supported)
check("unit mismatch rejected", not ground("Le congé de paternité dure 25 mois [1].", [1], [P2]).supported)
check("meaning mismatch rejected (value of another row)",
      not ground("Pour une naissance, vous avez 5 jours [1].", [1], [P1]).supported)
check("meaning match accepted", ground("Pour une naissance ou une adoption, 3 jours sont accordés [1].", [1], [P1]).supported)
check("percentage of a cited figure accepted",
      ground("La part salariale est de 75,20 € [1].", [1], ["Formule Famille : 188 € par mois, part employeur 60 %."]).supported)
g = ground("Le plafond d'hôtel à Lyon est de 120 € par nuit [1][2].", [1, 2], [P3, P4], sources=["note.pdf", "faq.html"])
check("contradiction between two documents → not supported", not g.supported and g.conflict, g.conflict)
g = ground("Le plafond d'hôtel à Lyon est de 120 € par nuit [1].", [1], [P3, P4], sources=["note.pdf", "faq.html"])
check("uncited contradicting passage ignored", g.supported, g)
check("no citation and no support → not supported", not ground("Le budget est de 999 €.", [], [P1, P2]).supported)
check("attribution from content", ground("Le congé de paternité est de 25 jours calendaires.", [], [P1, P2]).cited == [2])
check("computed result accepted", ground("Soit 2,80 € × 20 jours = 56 € par mois [1].", [1],
                                         ["Indemnité : 2,80 € par jour télétravaillé, 20 jours maximum."]).supported)
check("employee code is not a figure", numbers("le salarié MNT-0035 a 25 jours") == {25.0})
check("table row read with its header",
      ground("Le grade G5 a un bonus cible de 8 % [1].", [1],
             ["| Grade | Statut | Min | Max | Bonus cible (%) |\n|---|---|---|---|---|\n| G5 | Cadre | 46 000 | 64 000 | 8 |"]).supported)
check("same document twice is not a contradiction",
      ground("Le plafond d'hôtel à Lyon est de 120 € par nuit [1][2].", [1, 2], [P3, P4], sources=["note.pdf", "note.pdf"]).supported)
check("renumber markers", renumber("A [2]. B [3]. C [9].", [2, 3], {2: 1, 3: 1}) == "A [1]. B [1]. C.")

print(f"→ {sum(results)}/{len(results)} checks passed")
sys.exit(0 if all(results) else 1)
