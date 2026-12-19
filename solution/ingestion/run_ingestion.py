"""Ingest the SharePoint export into the document store (schema docs).

  python -m ingestion.run_ingestion --url postgresql://mnt_ingest:change_me_ingest@localhost:5434/mednumtrust
  (run from the solution/ folder)

Steps: manifest → extraction (PDF text layer, HTML, offline OCR/VLM) → sanitisation →
chunking (header + fixed) → SQL (documents, chunks, doc_tables, structured tables).
Also writes:
  data/chunks.jsonl                 chunks to embed offline (key + sha, so embeddings can be re-attached)
  benchmarks/ingestion_report.json  every metric of the "Ingestion" sections of the report
Re-running is idempotent: the docs schema is emptied and rebuilt in one transaction.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

import psycopg
from psycopg.types.json import Jsonb

from . import ocr_merge, structured
from .blocks import Extraction
from .chunking import STRATEGIES
from .html_extract import extract_html, html_locator
from .pdf_extract import _read_pages, build_extraction, learn_boilerplate, section_locator
from .sanitizer import sanitize

SOL = Path(__file__).resolve().parents[1]
ROOT = SOL.parent
SP = ROOT / "data" / "sharepoint"


def load_manifest() -> list[dict]:
    docs = json.loads((SP / "sharepoint_manifest.json").read_text(encoding="utf-8"))
    for d in docs:
        m = re.search(r"Superseded by (\S+)", d.get("notes") or "")
        d["superseded_by"] = m.group(1) if m else None
    return docs


def extract_all(manifest: list[dict], ocr: dict) -> list[Extraction]:
    pdf_docs = [d for d in manifest if d["file_type"].startswith("pdf")]
    raw = {d["source_id"]: _read_pages(SP / d["source_id"]) for d in pdf_docs}
    bp = learn_boilerplate([raw[d["source_id"]] for d in pdf_docs if d["file_type"] == "pdf"] or list(raw.values()))
    out = []
    for d in manifest:
        sid = d["source_id"]
        if d["file_type"].startswith("pdf"):
            ex = build_extraction(sid, raw[sid], bp, d["title"])
            ex.stats["method"] = "pdfplumber"
            extra, meta = ocr_merge.blocks_for(sid, ocr)
            if extra:
                ex.blocks += extra
                ex.stats["ocr_vlm"] = meta
                ex.stats["method"] = f"pdfplumber+{meta['engine']}" if ex.stats["chars_kept"] else meta["engine"]
            elif d["file_type"] in ("pdf-scan", "pdf-image"):
                ex.stats["ocr_vlm"] = "MISSING — run notebooks/01_ocr_vlm.ipynb"
            ex.locator_fn = section_locator
        else:
            ex = extract_html(SP / sid, sid, d["title"])
            ex.stats["method"] = "beautifulsoup"
            ex.locator_fn = html_locator
        out.append(ex)
    return out


def sanitize_blocks(ex: Extraction) -> dict[int, list]:
    """Clean visible text in place; returns {id(block): [finding dicts]}."""
    flags = {}
    for b in ex.blocks:
        if b.kind != "text":
            continue
        r = sanitize(b.text)
        if r.findings:
            b.text = r.text
            flags[id(b)] = [f.as_dict() for f in r.findings]
    ex.blocks = [b for b in ex.blocks if b.text.strip()]
    return flags


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="postgresql://mnt_ingest:change_me_ingest@localhost:5434/mednumtrust")
    ap.add_argument("--ocr", default=str(SOL / "data" / "ocr_outputs.json"))
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.perf_counter()

    manifest = load_manifest()
    ocr = ocr_merge.load(Path(a.ocr))
    extractions = extract_all(manifest, ocr)
    by_sid = {d["source_id"]: d for d in manifest}

    chunks, tables, structured_rows = [], [], {"expense_caps": [], "leave_entitlements": [], "telework_rules": [], "mutuelle_rates": []}
    report_docs = []
    for ex in extractions:
        flags = sanitize_blocks(ex)
        for name, fn in STRATEGIES.items():
            chunks += fn(ex, ex.locator_fn, flags)
        for b in ex.blocks:
            if b.kind != "table" or not b.table:
                continue
            loc = ex.locator_fn(b)
            tables.append((ex.source_id, loc, b))
            structured_rows["expense_caps"] += structured.expense_caps(b, ex.source_id, loc)
            structured_rows["leave_entitlements"] += structured.leave_entitlements(b, ex.source_id, loc)
            structured_rows["telework_rules"] += structured.telework_rules(b, ex.source_id, loc)
            structured_rows["mutuelle_rates"] += structured.mutuelle_rates(b, ex.source_id, loc, b.content_type)
        ex.stats["injections"] = [f.as_dict() for f in ex.hidden] + [f for fl in flags.values() for f in fl]
        report_docs.append({"source_id": ex.source_id, "file_type": by_sid[ex.source_id]["file_type"],
                            "status": by_sid[ex.source_id]["status"], "title": ex.title,
                            "n_blocks": len(ex.blocks), **ex.stats})

    # ---------------------------------------------------------------- SQL
    with psycopg.connect(a.url) as conn, conn.transaction():
        cur = conn.cursor()
        for t in ("expense_caps", "leave_entitlements", "telework_rules", "mutuelle_rates", "doc_tables"):
            cur.execute(f"DELETE FROM docs.{t}")
        cur.execute("DELETE FROM docs.documents")            # cascades to chunks and embeddings
        ids = {}
        for d, ex in zip(manifest, extractions):
            path = SP / d["source_id"]
            cur.execute(
                """INSERT INTO docs.documents (source_id, title, site, library, file_type, version, status, modified,
                       author, language, superseded_by, notes, sha256, n_pages, extraction)
                   VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING document_id""",
                (d["source_id"], d["title"], d["site"], d["library"], d["file_type"], d["version"], d["status"],
                 d["modified"], d["author"], d["language"], d["superseded_by"], d["notes"] or None,
                 hashlib.sha256(path.read_bytes()).hexdigest(), ex.n_pages, Jsonb(ex.stats)))
            ids[d["source_id"]] = cur.fetchone()[0]
        with cur.copy("COPY docs.chunks (document_id, strategy, position, page, section_path, locator, content, "
                      "content_type, lang, n_tokens, injection_flag, injection_details) FROM STDIN") as cp:
            for c in chunks:
                cp.write_row((ids[c.source_id], c.strategy, c.position, c.page, c.section_path or None, c.locator,
                              c.content, c.content_type, by_sid[c.source_id]["language"], c.n_tokens,
                              c.injection_flag, json.dumps(c.injection_details) if c.injection_details else None))
        for sid, loc, b in tables:
            cur.execute("INSERT INTO docs.doc_tables (document_id, locator, caption, header, rows, method) VALUES (%s,%s,%s,%s,%s,%s)",
                        (ids[sid], loc, b.section_label or None, Jsonb(b.table[0]), Jsonb(b.table[1:]), b.content_type))
        for table, rows in structured_rows.items():
            for r in rows:
                cols = list(r)
                cur.execute(f"INSERT INTO docs.{table} ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
                            "ON CONFLICT DO NOTHING", [r[c] for c in cols])

    # ---------------------------------------------------------------- files
    (SOL / "data").mkdir(exist_ok=True)
    with open(SOL / "data" / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps({"key": c.key, "sha": c.sha, "source_id": c.source_id, "strategy": c.strategy,
                                "position": c.position, "locator": c.locator, "content": c.content}, ensure_ascii=False) + "\n")

    def strat(name):
        cs = [c for c in chunks if c.strategy == name]
        return {"n_chunks": len(cs), "avg_tokens": round(sum(c.n_tokens for c in cs) / max(1, len(cs)), 1),
                "max_tokens": max((c.n_tokens for c in cs), default=0),
                "chunks_per_doc": round(len(cs) / len(extractions), 2)}

    html = [r for r in report_docs if r["file_type"] == "html"]
    pdf = [r for r in report_docs if r["file_type"] == "pdf"]
    injections = [dict(i, source_id=r["source_id"]) for r in report_docs for i in r["injections"]]
    report = {
        "documents": report_docs,
        "summary": {
            "n_documents": len(report_docs),
            "pdf_text": {"n": len(pdf),
                         "avg_seconds_per_page": round(sum(r["seconds_per_page"] for r in pdf) / max(1, len(pdf)), 4),
                         "avg_boilerplate_ratio": round(sum(r["boilerplate_ratio"] for r in pdf) / max(1, len(pdf)), 4),
                         "tables": sum(r["n_tables"] for r in pdf)},
            "html": {"n": len(html),
                     "avg_boilerplate_ratio": round(sum(r["boilerplate_ratio"] for r in html) / max(1, len(html)), 4),
                     "avg_sections_per_page": round(sum(r["n_sections"] for r in html) / max(1, len(html)), 2),
                     "tables": sum(r["n_tables"] for r in html)},
            "chunking": {name: strat(name) for name in STRATEGIES},
            "injections_detected": len(injections),
            "injections": injections,
            "structured_rows": {k: len(v) for k, v in structured_rows.items()},
            "seconds_total": round(time.perf_counter() - t0, 2),
        },
    }
    (SOL / "benchmarks").mkdir(exist_ok=True)
    (SOL / "benchmarks" / "ingestion_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    s = report["summary"]
    print(f"documents: {s['n_documents']}  |  PDF boilerplate removed: {s['pdf_text']['avg_boilerplate_ratio']:.1%}"
          f"  |  HTML boilerplate removed: {s['html']['avg_boilerplate_ratio']:.1%}")
    for name, st in s["chunking"].items():
        print(f"chunks[{name}]: {st}")
    print(f"injections detected: {s['injections_detected']}")
    for i in injections:
        print(f"   - {i['source_id']} [{i['where']}] {i['rules']}: {i['text'][:90]}")
    print(f"structured rows: {s['structured_rows']}")
    missing = [r["source_id"] for r in report_docs if isinstance(r.get("ocr_vlm"), str)]
    if missing:
        print(f"WARNING OCR/VLM missing for: {missing}")
    print(f"done in {s['seconds_total']} s")


if __name__ == "__main__":
    main()
