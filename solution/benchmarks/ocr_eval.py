"""Score OCR (Tesseract) vs VLM (Qwen2.5-VL) vs fusion on the image-only documents, and pick the
engine used for indexing.

Inputs : data/ocr_outputs.json      (raw engine outputs produced on Colab by notebooks/01_ocr_vlm.ipynb)
         data/ocr_ground_truth.json (hand-checked reference)
Outputs: data/ocr_outputs.json      (+ "fusion" texts, metrics, selected engine)
         benchmarks/ocr_report.json (tables for report §1)

  python solution/benchmarks/ocr_eval.py

Metrics
  * CER / WER (jiwer) on page 1 of the scan, strict and normalised (accents + case removed):
    the VLM "corrects" the unaccented scan (SANTE → SANTÉ), which the strict score penalises.
  * table cell accuracy: cells of the contributions table recovered exactly (normalised).
  * org chart: entity recall (all keywords of a fact anywhere in the output) and relation recall
    (all keywords on the SAME line → the engine linked the committee to its chair).
Fusion = VLM output + the Tesseract lines (≥ 5 words) that the VLM dropped (fuzzy partial match < 85).
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

import jiwer
from rapidfuzz import fuzz

SOL = Path(__file__).resolve().parents[1]
OUT = SOL / "data" / "ocr_outputs.json"
GT = SOL / "data" / "ocr_ground_truth.json"
REPORT = SOL / "benchmarks" / "ocr_report.json"
SCAN = "RH-Accords/Accord_Mutuelle_Prevoyance_2025_SCAN.pdf"
ORG = "Direction/Organigramme_Gouvernance_2026.pdf"


def strip_md(s: str) -> str:
    s = re.sub(r"^\s*#+\s*", "", s or "", flags=re.M)
    s = re.sub(r"^\s*\|?\s*:?-{2,}[-|:\s]*$", "", s, flags=re.M)
    return s.replace("|", " ")


def plain(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "").encode("ascii", "ignore").decode()
    return " ".join(s.lower().split())


def text_metrics(ref: str, hyp: str) -> dict:
    r, h = " ".join(strip_md(ref).split()), " ".join(strip_md(hyp).split())
    return {"cer": round(jiwer.cer(r, h), 4), "wer": round(jiwer.wer(r, h), 4),
            "cer_normalised": round(jiwer.cer(plain(r), plain(h)), 4),
            "wer_normalised": round(jiwer.wer(plain(r), plain(h)), 4)}


def md_tables(text: str) -> list[list[list[str]]]:
    tables, cur = [], []
    for line in (text or "").splitlines():
        if line.strip().startswith("|"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
                cur.append(cells)
        elif cur:
            tables.append(cur)
            cur = []
    if cur:
        tables.append(cur)
    return tables


def table_cell_accuracy(gold: list[list[str]], hyp_text: str) -> dict:
    gold_cells = [plain(c) for row in gold for c in row]
    best = 0
    for t in md_tables(hyp_text):
        got = [plain(c) for row in t for c in row]
        hits = sum(1 for i, g in enumerate(gold_cells) if i < len(got) and got[i] == g)
        best = max(best, hits)
    return {"cells_correct": best, "cells_total": len(gold_cells), "accuracy": round(best / len(gold_cells), 4)}


def fact_recall(facts: list[list[str]], text: str) -> dict:
    full, lines = plain(text), [plain(ln) for ln in (text or "").splitlines()]
    ent = [f for f in facts if all(plain(k) in full for k in f)]
    rel = [f for f in facts if any(all(plain(k) in ln for k in f) for ln in lines)]
    return {"facts_total": len(facts),
            "entity_recall": round(len(ent) / len(facts), 4),
            "relation_recall": round(len(rel) / len(facts), 4),
            "missing_relations": [" + ".join(f) for f in facts if f not in rel]}


def fuse(vlm: str, tess: str) -> tuple[str, list[str]]:
    base = plain(vlm)
    extra = [ln.strip() for ln in (tess or "").splitlines()
             if len(ln.split()) >= 5 and fuzz.partial_ratio(plain(ln), base) < 85]
    return (vlm.rstrip() + ("\n\n" + "\n".join(extra) if extra else "")), extra


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = json.loads(OUT.read_text(encoding="utf-8"))
    gt = json.loads(GT.read_text(encoding="utf-8"))
    report = {"scan": {}, "org": {}}

    # ------------------------------------------------------------------ scanned agreement
    s, g = out[SCAN], gt[SCAN]
    for p in s["pages"]:
        p["fusion"], p["fusion_added"] = fuse(p["vlm"], p["tesseract"])
    p1 = s["pages"][0]
    scan_rows = {}
    for eng in ("tesseract", "vlm", "fusion"):
        m = text_metrics(g["pages"]["1"], p1[eng])
        m["table"] = table_cell_accuracy(g["table"], p1[eng])
        scan_rows[eng] = m
    sec = {"tesseract": sum(p["seconds"]["tesseract"] for p in s["pages"]) / len(s["pages"]),
           "vlm": sum(p["seconds"]["vlm"] for p in s["pages"]) / len(s["pages"])}
    sec["fusion"] = sec["tesseract"] + sec["vlm"]
    for eng in scan_rows:
        scan_rows[eng]["seconds_per_page"] = round(sec[eng], 2)
    # Selection: the contributions table is the content users ask about → table accuracy first,
    # then normalised CER (accents added by the VLM are harmless for retrieval).
    sel = max(scan_rows, key=lambda e: (scan_rows[e]["table"]["accuracy"], -scan_rows[e]["cer_normalised"]))
    s["selected"] = sel
    s["metrics"] = {"page1": scan_rows, "selection_rule": "max table cell accuracy, then min normalised CER",
                    "vlm_model": s.get("metrics", {}).get("seconds_per_page", {}).get("vlm_model"),
                    "gpu": s.get("metrics", {}).get("seconds_per_page", {}).get("gpu")}
    report["scan"] = s["metrics"] | {"selected": sel, "ground_truth_verified": g.get("verified_by_human")}

    # ------------------------------------------------------------------ org chart
    o, go = out[ORG], gt[ORG]
    d = o["image_descriptions"][0]
    d.setdefault("vlm", d["text"])
    d["tesseract"] = o.get("tesseract_raw", "")
    d["fusion"], added = fuse(d["vlm"], d["tesseract"])
    org_rows = {eng: fact_recall(go["facts"], d[eng]) for eng in ("tesseract", "vlm", "fusion")}
    secs = o.get("metrics", {}).get("seconds", {})
    for eng in org_rows:
        org_rows[eng]["seconds"] = round(secs.get("tesseract", 0) + secs.get("vlm", 0), 2) if eng == "fusion" else secs.get(eng)
    osel = max(org_rows, key=lambda e: (org_rows[e]["relation_recall"], org_rows[e]["entity_recall"]))
    o["selected"] = osel
    d["text"] = d[osel]
    o["metrics"] = {"facts": org_rows, "fusion_added_lines": added,
                    "selection_rule": "max relation recall, then entity recall"}
    report["org"] = o["metrics"] | {"selected": osel, "ground_truth_verified": go.get("verified_by_human")}

    # The notebook's own ground-truth fields were placeholders: point to the reference actually used.
    ref = "see data/ocr_ground_truth.json (reference used for every metric of this file)"
    s.pop("ground_truth", None)
    o.pop("facts_ground_truth", None)
    s["ground_truth_ref"] = o["ground_truth_ref"] = ref

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("Scanned agreement, page 1")
    print(f"  {'engine':<10} {'CER':>6} {'WER':>6} {'CER*':>6} {'WER*':>6} {'table cells':>12} {'s/page':>7}")
    for e, m in scan_rows.items():
        t = m["table"]
        print(f"  {e:<10} {m['cer']:>6.3f} {m['wer']:>6.3f} {m['cer_normalised']:>6.3f} {m['wer_normalised']:>6.3f}"
              f" {t['cells_correct']:>5}/{t['cells_total']:<6} {m['seconds_per_page']:>7}")
    print("  (* = accents and case removed)   selected:", sel)
    print("Org chart")
    for e, m in org_rows.items():
        print(f"  {e:<10} entity recall {m['entity_recall']:.2f}   relation recall {m['relation_recall']:.2f}"
              f"   missing: {m['missing_relations'][:4]}")
    print("  selected:", osel, "| fusion added:", added)


if __name__ == "__main__":
    main()
