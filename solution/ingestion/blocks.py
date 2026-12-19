"""Common representation produced by every extractor (PDF, HTML, OCR/VLM)."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Block:
    kind: str                       # 'text' | 'table'
    text: str                       # paragraph text, or the table rendered as Markdown
    page: int | None = None         # PDF page (1-based); None for HTML
    section: list[str] = field(default_factory=list)   # heading path, e.g. ['3. Indemnisation et équipement']
    table: list[list[str]] | None = None               # raw rows (header first) when kind == 'table'
    content_type: str = "text"      # text | table | ocr | vlm

    @property
    def section_label(self) -> str:
        return " > ".join(self.section)


@dataclass
class Extraction:
    source_id: str
    title: str
    blocks: list[Block]
    n_pages: int | None = None
    hidden: list = field(default_factory=list)          # sanitizer.Finding for removed hidden content
    stats: dict = field(default_factory=dict)


def table_to_markdown(rows: list[list[str]]) -> str:
    rows = [[" ".join((c or "").split()) for c in r] for r in rows if any((c or "").strip() for c in r)]
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)
