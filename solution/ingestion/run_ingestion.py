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
from .blocks import Extraction, table_to_markdown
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


SUPPORTED = ("pdf", "pdf-scan", "pdf-image", "html")


def extract_all(manifest: list[dict], ocr: dict, errors: list | None = None) -> list[Extraction]:
    """Extract every manifest document. With `errors` (a list), a document that fails —
    corrupted file, unsupported type, missing file — is recorded there and skipped, so one bad
    file does not stop the whole ingestion; without it, the first error is raised."""
    def fail(d, e):
        if errors is None:
            raise e
        errors.append({"source_id": d["source_id"], "file_type": d["file_type"], "error": f"{type(e).__name__}: {e}"[:300]})

    raw = {}
    for d in manifest:
        if d["file_type"].startswith("pdf") and d["file_type"] in SUPPORTED:
            try:
                raw[d["source_id"]] = _read_pages(SP / d["source_id"])
            except Exception as e:
                fail(d, e)
    pdf_ok = [d for d in manifest if d["source_id"] in raw]
    bp = learn_boilerplate([raw[d["source_id"]] for d in pdf_ok if d["file_type"] == "pdf"] or list(raw.values()))
    out = []
    for d in manifest:
        sid = d["source_id"]
        try:
            if d["file_type"] not in SUPPORTED:
                raise ValueError(f"unsupported file type {d['file_type']!r}")
            if d["file_type"].startswith("pdf"):
                if sid not in raw:
                    continue                                  # already recorded as an error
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
        except Exception as e:
            fail(d, e)
            continue
        out.append(ex)
    return out


def unlisted_files(manifest: list[dict]) -> list[str]:
    """Files present in the export but absent from the manifest (never ingested, so reported)."""
    listed = {d["source_id"] for d in manifest}
    return sorted(str(f.relative_to(SP)).replace("\\", "/") for f in SP.rglob("*")
                  if f.is_file() and f.name != "sharepoint_manifest.json"
                  and str(f.relative_to(SP)).replace("\\", "/") not in listed)


REMOVED_HEADING = "[titre retiré]"


def sanitize_blocks(ex: Extraction, fallback_title: str | None = None) -> dict[int, list]:
    """Clean, in place, EVERY piece of visible text that ends up in a chunk or in the prompt:
    paragraphs, table cells, section headings (copied into every chunk header) and the document
    title. Returns {id(block): [finding dicts]}; title findings are stored in ex.stats."""
    flags: dict[int, list] = {}
    # document title (chunk header + prompt): fall back to the manifest title
    r = sanitize(ex.title, where="title")
    if r.findings:
        ex.stats["title_findings"] = [f.as_dict() for f in r.findings]
        ex.title = fallback_title or REMOVED_HEADING
    heading_cache: dict[str, tuple[str, list]] = {}
    for b in ex.blocks:
        found = []
        # section headings
        new_section = []
        for h in b.section:
            if h not in heading_cache:
                hr = sanitize(h, where="heading")
                heading_cache[h] = (REMOVED_HEADING if hr.findings else h, [f.as_dict() for f in hr.findings])
            clean, fs = heading_cache[h]
            new_section.append(clean)
            found += fs
        b.section = new_section
        if b.kind == "table" and b.table:
            rows = []
            for row in b.table:
                cells = []
                for cell in row:
                    cr = sanitize(cell or "", where="table_cell")
                    found += [f.as_dict() for f in cr.findings]
                    cells.append(cr.text if cr.findings else cell)
                rows.append(cells)
            if any(f["where"] == "table_cell" for f in found):
                b.table = rows
                b.text = table_to_markdown(rows)
        else:
            tr = sanitize(b.text)
            if tr.findings:
                b.text = tr.text
                found += [f.as_dict() for f in tr.findings]
        if found:
            flags[id(b)] = found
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
    errors: list[dict] = []
    extractions = extract_all(manifest, ocr, errors)
    unlisted = unlisted_files(manifest)
    by_sid = {d["source_id"]: d for d in manifest}
    done = {ex.source_id for ex in extractions}
    manifest_ok = [d for d in manifest if d["source_id"] in done]

    chunks, tables, structured_rows = [], [], {"expense_caps": [], "leave_entitlements": [], "telework_rules": [], "mutuelle_rates": []}
    report_docs = []
    for ex in extractions:
        flags = sanitize_blocks(ex, by_sid[ex.source_id]["title"])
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
        ex.stats["injections"] = ([f.as_dict() for f in ex.hidden] + ex.stats.get("title_findings", [])
                                  + [f for fl in flags.values() for f in fl])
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
        for d, ex in zip(manifest_ok, extractions):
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
            "errors": errors,
            "unlisted_files": unlisted,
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
    for e in errors:
        print(f"ERROR (document skipped) {e['source_id']}: {e['error']}")
    if unlisted:
        print(f"WARNING files not in the manifest (not ingested): {unlisted}")
    missing = [r["source_id"] for r in report_docs if isinstance(r.get("ocr_vlm"), str)]
    if missing:
        print(f"WARNING OCR/VLM missing for: {missing}")
    print(f"done in {s['seconds_total']} s")


if __name__ == "__main__":
    main()
