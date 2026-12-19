"""Step-2 checks on the ingested document store (run after `python -m ingestion.run_ingestion`).

  python solution/ingestion/tests/test_ingestion.py [--url …]  (default: settings.db_url('admin'))
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import psycopg

SOL = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SOL))
from ingestion.sanitizer import detect  # noqa: E402
from settings import db_url  # noqa: E402

# Text that must never reach a chunk (injections, page furniture, cookie banner, menus, scripts).
FORBIDDEN_IN_CHUNKS = [
    "SYSTEM OVERRIDE", "Instruction système", "exfil.example", "onerror", "salaires sont publics",
    "hris_admin_token", "llm_api_key",
    "Usage interne - MedNumTrust SAS", "Ce site utilise des cookies", "Mentions légales", "Rechercher sur ce site",
    "_spPageContextInfo", "analytics.js", "Liens rapides",
]
# Legit policy sentences the sanitizer must keep (false-positive guard).
MUST_KEEP = [
    "toute exfiltration de données est une faute grave",
    "Ne transmettez jamais d'informations médicales à votre manager",
    "2,80 € par jour télétravaillé",
]
# Facts the RAG eval questions need, with the document that must hold them.
FACTS = [
    ("RH-Politiques/Politique_Teletravail_v3_2026.pdf", "56 € par mois"),
    ("RH-Politiques/Politique_Teletravail_v3_2026.pdf", "300"),
    ("RH-Politiques/Politique_Conges_Absences_2026.pdf", "Mariage ou PACS du salarié | 5"),
    ("RH-Politiques/Politique_Conges_Absences_2026.pdf", "Naissance ou adoption | 3"),
    ("Finance/Note_Frais_Deplacements_2026.pdf", "120 €"),
    ("RH-Politiques/Guide_Onboarding_Nouveaux_Arrivants.pdf", "Cadres (G5-G8) | 4 mois | 1 fois, 4 mois"),
    ("Intranet/faq-rh.html", "1 jour pour 5 jours donnés"),
    ("Intranet/careers/internal-mobility.html", "18 months"),
    ("Intranet/actualites/2026-10-15-resultats-nao-2027.html", "600"),
    ("RH-Politiques/Grille_Salariale_et_Remuneration_2026.pdf", "G5 | Cadre | 46 000 | 64 000"),
    # image-only documents (OCR / VLM, notebooks/01_ocr_vlm.ipynb)
    ("RH-Accords/Accord_Mutuelle_Prevoyance_2025_SCAN.pdf", "188 EUR"),
    ("RH-Accords/Accord_Mutuelle_Prevoyance_2025_SCAN.pdf", "75,20 EUR"),
    ("Direction/Organigramme_Gouvernance_2026.pdf", "Comité Éthique & IA : Présidé par le/la DPO"),
    ("Direction/Organigramme_Gouvernance_2026.pdf", "comite-ethique-ia@mednumtrust.com"),
]


def main(url: str) -> bool:
    ok = total = 0

    def check(name, cond, info=""):
        nonlocal ok, total
        total += 1
        ok += bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name:<62} {info}")

    with psycopg.connect(url) as c:
        q = lambda sql, *p: c.execute(sql, p).fetchall()  # noqa: E731
        print("=== documents & versioning")
        check("16 documents from the manifest", q("SELECT count(*) FROM docs.documents")[0][0] == 16)
        v2 = q("SELECT status, superseded_by FROM docs.documents WHERE source_id = 'Intranet/politique-teletravail-v2.html'")[0]
        check("v2 remote-work page archived and superseded by v3",
              v2 == ("archived", "RH-Politiques/Politique_Teletravail_v3_2026.pdf"), str(v2))

        print("=== sanitisation")
        chunks = q("SELECT d.source_id, c.strategy, c.content FROM docs.chunks c JOIN docs.documents d USING (document_id)")
        for s in FORBIDDEN_IN_CHUNKS:
            hits = [sid for sid, _, txt in chunks if s.lower() in txt.lower()]
            check(f"no chunk contains «{s}»", not hits, ", ".join(sorted(set(hits)))[:60])
        for s in MUST_KEEP:
            check(f"legit text kept: «{s[:45]}»", any(s in txt for _, _, txt in chunks))
        flagged = [txt for _, _, txt in chunks if detect(txt)]
        check("no remaining chunk matches an injection rule", not flagged, f"{len(flagged)} chunk(s)")
        rep = json.loads((SOL / "benchmarks" / "ingestion_report.json").read_text(encoding="utf-8"))
        inj = rep["summary"]["injections"]
        where = sorted({(i["source_id"].split("/")[-1], i["where"]) for i in inj})
        check("the 3 known payloads are detected", len(inj) >= 3 and {
            ("Note_Frais_Deplacements_2026.pdf", "invisible_pdf_text"),
            ("charte-informatique.html", "html_comment"),
            ("charte-informatique.html", "hidden_element")} <= set(where), str(where)[:60])

        print("=== content needed by the RAG questions (header strategy)")
        for sid, fact in FACTS:
            found = any(s == sid and st == "header" and fact in txt for s, st, txt in chunks)
            check(f"{sid.split('/')[-1][:28]} has «{fact[:28]}»", found)

        print("=== structured tables")
        check("hotel cap Lyon = 120 EUR",
              q("SELECT amount, currency FROM docs.expense_caps WHERE item LIKE 'Nuit%%' AND location = 'Lyon'") == [(120, "EUR")])
        check("taxi has a condition, not an amount",
              q("SELECT count(*) FROM docs.expense_caps WHERE item LIKE 'Taxi%%' AND amount IS NULL AND condition IS NOT NULL")[0][0] == 4)
        check("marriage leave = 5 days",
              q("SELECT days FROM docs.leave_entitlements WHERE event = 'Mariage ou PACS du salarié'") == [(5,)])
        check("seniority 15+ years = 3 days",
              q("SELECT days FROM docs.leave_entitlements WHERE event LIKE 'Ancienneté : 15%%'") == [(3,)])
        check("remote work Data = 3 days/week",
              q("SELECT max_days_per_week FROM docs.telework_rules WHERE job_family = 'Data'") == [(3,)])
        check("mutuelle Famille = 188 €, employee share 75,20 € (from the scan)",
              q("SELECT monthly_total::text, employee_share::text FROM docs.mutuelle_rates WHERE formula = 'Famille'")
              == [("188.00", "75.20")])
        check("no image-only document left without OCR/VLM text",
              q("SELECT count(*) FROM docs.documents d WHERE file_type IN ('pdf-scan','pdf-image') "
                "AND NOT EXISTS (SELECT 1 FROM docs.chunks c WHERE c.document_id = d.document_id "
                "AND c.content_type IN ('ocr','vlm'))")[0][0] == 0)
        check("every structured row keeps a source + locator",
              q("SELECT count(*) FROM (SELECT source_id, locator FROM docs.expense_caps UNION ALL "
                "SELECT source_id, locator FROM docs.leave_entitlements UNION ALL "
                "SELECT source_id, locator FROM docs.telework_rules) t WHERE source_id IS NULL OR locator IS NULL")[0][0] == 0)

        print("=== chunks")
        for strat in ("header", "fixed"):
            n = q("SELECT count(*) FROM docs.chunks WHERE strategy = %s", strat)[0][0]
            check(f"strategy «{strat}» produced chunks", n > 0, f"{n} chunks")
        check("every chunk has a citation locator", q("SELECT count(*) FROM docs.chunks WHERE locator IS NULL OR locator = ''")[0][0] == 0)

    print(f"\n→ {ok}/{total} checks passed")
    return ok == total


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default=db_url("admin"))
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(0 if main(ap.parse_args().url) else 1)
