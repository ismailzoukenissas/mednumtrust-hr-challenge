"""Merge OCR / VLM outputs produced offline (notebooks/01_ocr_vlm.ipynb on a GPU) into blocks.

Expected file: solution/data/ocr_outputs.json
{
  "<source_id>": {
    "selected": "vlm" | "tesseract",          # engine kept for indexing (chosen on CER/WER)
    "pages": [ {"page": 1, "tesseract": "...", "vlm": "...", "seconds": {"tesseract": 1.2, "vlm": 9.8}} ],
    "image_descriptions": [ {"page": 1, "text": "..."} ]      # optional, for image-only content
  }
}
VLM text is Markdown: '#' headings, '|' tables, paragraphs separated by blank lines.
OCR text is untrusted like any document text: it goes through the sanitizer too.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from .blocks import Block, table_to_markdown

_HEADING = re.compile(r"^\s*(#{1,4}\s+.+|(Article|ARTICLE)\s+\d+.*|\d{1,2}[.)]\s+[A-ZÀ-Ý].{0,80})$")


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def _table_rows(lines: list[str]) -> list[list[str]]:
    rows = []
    for ln in lines:
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):     # separator line
            continue
        rows.append(cells)
    return rows


def blocks_from_text(text: str, page: int, content_type: str, base_section: list[str] | None = None) -> list[Block]:
    blocks: list[Block] = []
    section = list(base_section or [])
    para: list[str] = []
    table: list[str] = []

    def flush_para():
        nonlocal para
        if para:
            blocks.append(Block(kind="text", text=" ".join(para), page=page, section=list(section), content_type=content_type))
            para = []

    def flush_table():
        nonlocal table
        if table:
            rows = _table_rows(table)
            if rows:
                blocks.append(Block(kind="table", text=table_to_markdown(rows), page=page, section=list(section),
                                    table=rows, content_type=content_type))
            table = []

    for raw in (text or "").splitlines():
        line = raw.strip()
        if line.startswith("|"):
            flush_para()
            table.append(line)
            continue
        flush_table()
        if not line:
            flush_para()
            continue
        if _HEADING.match(line) and len(line) < 100:
            flush_para()
            section = list(base_section or []) + [line.lstrip("#").strip()]
            continue
        para.append(line)
    flush_para()
    flush_table()
    return blocks


def blocks_for(source_id: str, ocr: dict) -> tuple[list[Block], dict]:
    """Blocks for one document from the offline OCR/VLM results, plus metadata for the report."""
    entry = ocr.get(source_id)
    if not entry:
        return [], {}
    engine = entry.get("selected", "vlm")
    ctype = "vlm" if engine == "vlm" else "ocr"
    blocks: list[Block] = []
    for p in entry.get("pages", []):
        blocks += blocks_from_text(p.get(engine) or "", p["page"], ctype)
    for d in entry.get("image_descriptions", []):
        blocks += blocks_from_text(d["text"], d["page"], "vlm", base_section=["Organigramme (image)"])
    meta = {"engine": engine, "metrics": entry.get("metrics"), "seconds": [p.get("seconds") for p in entry.get("pages", [])]}
    return blocks, meta
