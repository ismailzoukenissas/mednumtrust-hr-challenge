"""PDF extraction with pdfplumber (text layer only; scans and images are handled by OCR/VLM).

Per page:
  * invisible characters (white fill or font size < 3 pt) are removed from the text and logged
    — this is how the injection hidden in Note_Frais_Deplacements_2026.pdf is written;
  * tables are detected (pdfplumber lattice/stream finder), kept as tables (rows + Markdown) and
    their characters removed from the running text so they are not duplicated;
  * remaining lines are classified as header/footer (boilerplate), document title, section heading
    (bold, 11–15 pt) or body text.

Header/footer detection is corpus-based, not hard-coded: a line in the top or bottom margin is
boilerplate when its digit-normalised text repeats on ≥ 2 pages of the corpus, or when its style
(font size + colour) is a "margin style" seen on most pages of the corpus.
"""
from __future__ import annotations

import re
import statistics
import time
from collections import Counter
from pathlib import Path

import pdfplumber

from .blocks import Block, Extraction, table_to_markdown
from .sanitizer import inspect_hidden

MARGIN_TOP = 0.09       # fraction of page height
MARGIN_BOTTOM = 0.91
HEADING_RE = re.compile(r"^(\d{1,2})\.\s+\S")


def _visible(obj) -> bool:
    if obj.get("object_type") != "char":
        return True
    if obj.get("size", 10) < 3:
        return False
    col = obj.get("non_stroking_color")
    if isinstance(col, (tuple, list)) and len(col) in (1, 3) and all(isinstance(v, (int, float)) for v in col):
        if min(col) >= 0.95:                    # white (gray 1.0 or RGB 1,1,1) on white page
            return False
    return True


def _norm_line(t: str) -> str:
    return re.sub(r"\d+", "#", " ".join(t.split())).lower()


def _line_style(chars) -> tuple:
    size = round(statistics.median(c["size"] for c in chars), 1)
    col = chars[0].get("non_stroking_color")
    col = tuple(round(v, 2) for v in col) if isinstance(col, (tuple, list)) else col
    bold = sum("Bold" in c["fontname"] for c in chars) > len(chars) / 2
    return size, col, bold


def _read_pages(path: Path):
    """Raw per-page structure: lines (with style + position), tables, hidden text, char counts."""
    pages = []
    with pdfplumber.open(path) as pdf:
        for pno, page in enumerate(pdf.pages, 1):
            t0 = time.perf_counter()
            hidden_chars = [c for c in page.chars if not _visible(c)]
            hidden_text = ""
            if hidden_chars:
                hidden_text = page.filter(lambda o: o.get("object_type") == "char" and not _visible(o)).extract_text() or ""
            vis = page.filter(_visible)
            tables = vis.find_tables()
            bboxes = [t.bbox for t in tables]

            def outside(o, bbs=bboxes):
                if o.get("object_type") != "char":
                    return True
                x = (o["x0"] + o["x1"]) / 2
                y = (o["top"] + o["bottom"]) / 2
                return not any(b[0] <= x <= b[2] and b[1] <= y <= b[3] for b in bbs)

            lines = []
            for ln in vis.filter(outside).extract_text_lines(return_chars=True, strip=True):
                if not ln["text"].strip():
                    continue
                size, col, bold = _line_style(ln["chars"])
                lines.append({"text": ln["text"], "top": ln["top"], "bottom": ln["bottom"],
                              "size": size, "color": col, "bold": bold,
                              "margin": ln["top"] < page.height * MARGIN_TOP or ln["bottom"] > page.height * MARGIN_BOTTOM})
            tabs = [{"top": t.bbox[1], "rows": t.extract()} for t in tables]
            pages.append({"page": pno, "height": page.height, "lines": lines, "tables": tabs,
                          "hidden_text": hidden_text, "n_chars": len(page.chars), "n_hidden": len(hidden_chars),
                          "seconds": time.perf_counter() - t0})
    return pages


def learn_boilerplate(corpus_pages: list[list[dict]]) -> dict:
    """Learn, over all PDFs, which margin lines are page furniture (headers / footers)."""
    text_count, style_pages = Counter(), Counter()
    n_pages = 0
    for pages in corpus_pages:
        for p in pages:
            n_pages += 1
            seen_styles = set()
            for ln in p["lines"]:
                if ln["margin"]:
                    text_count[_norm_line(ln["text"])] += 1
                    seen_styles.add((ln["size"], ln["color"]))
            style_pages.update(seen_styles)
    repeated_texts = {t for t, c in text_count.items() if c >= 2}
    margin_styles = {s for s, c in style_pages.items() if c >= 0.6 * n_pages}
    return {"texts": repeated_texts, "styles": margin_styles, "n_pages": n_pages}


def _is_boilerplate(ln: dict, bp: dict) -> bool:
    # the style rule only targets small print: a document title (16 pt) also sits near the top
    # of every first page and must not be mistaken for a running header
    return ln["margin"] and (_norm_line(ln["text"]) in bp["texts"]
                             or (ln["size"] < 9 and (ln["size"], ln["color"]) in bp["styles"]))


def build_extraction(source_id: str, pages: list[dict], bp: dict, fallback_title: str) -> Extraction:
    blocks: list[Block] = []
    hidden = []
    section: list[str] = []
    title = None
    removed_chars = kept_chars = 0
    para: list[str] = []
    para_page = None

    def flush():
        nonlocal para
        if para:
            blocks.append(Block(kind="text", text=" ".join(para).strip(), page=para_page, section=list(section)))
            para = []

    for p in pages:
        if p["hidden_text"].strip():
            f = inspect_hidden(p["hidden_text"], where="invisible_pdf_text")
            if f:
                f.text = f"[p.{p['page']}] " + f.text
                hidden.append(f)
        items = [("line", ln["top"], ln) for ln in p["lines"]] + [("table", t["top"], t) for t in p["tables"]]
        items.sort(key=lambda x: x[1])
        for kind, _, it in items:
            if kind == "table":
                flush()
                md = table_to_markdown(it["rows"])
                if md:
                    blocks.append(Block(kind="table", text=md, page=p["page"], section=list(section),
                                        table=[[" ".join((c or "").split()) for c in r] for r in it["rows"]],
                                        content_type="table"))
                    kept_chars += len(md)
                continue
            ln = it
            if _is_boilerplate(ln, bp):
                removed_chars += len(ln["text"])
                continue
            kept_chars += len(ln["text"])
            if ln["bold"] and ln["size"] >= 15:                       # document title
                flush()
                # a title may wrap over several lines: append while nothing else was read yet
                title = f"{title} {ln['text']}" if title and not section and not blocks else (title or ln["text"])
                continue
            if ln["bold"] and 11 <= ln["size"] < 15:                   # section heading
                flush()
                section = [ln["text"].strip()]
                para_page = p["page"]
                continue
            if not para:
                para_page = p["page"]
            elif para_page != p["page"]:
                flush()
                para_page = p["page"]
            para.append(ln["text"])
        flush()

    total = sum(p["n_chars"] for p in pages)
    stats = {
        "n_pages": len(pages),
        "chars_total": total,
        "chars_hidden_removed": sum(p["n_hidden"] for p in pages),
        "chars_boilerplate_removed": removed_chars,
        "chars_kept": kept_chars,
        "boilerplate_ratio": round(removed_chars / max(1, removed_chars + kept_chars), 4),
        "n_tables": sum(len(p["tables"]) for p in pages),
        "seconds_per_page": round(sum(p["seconds"] for p in pages) / max(1, len(pages)), 4),
    }
    return Extraction(source_id=source_id, title=title or fallback_title, blocks=blocks,
                      n_pages=len(pages), hidden=hidden, stats=stats)


def section_locator(block: Block) -> str:
    """'p.1 §3' style citation locator."""
    loc = f"p.{block.page}" if block.page else ""
    if block.section:
        m = HEADING_RE.match(block.section[-1])
        sec = f"§{m.group(1)}" if m else f"§ {block.section[-1][:40]}"
        loc = f"{loc} {sec}".strip()
    return loc or "document"
