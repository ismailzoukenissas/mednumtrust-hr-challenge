"""HTML extraction (SharePoint intranet pages) with BeautifulSoup.

1. Hidden content is removed BEFORE reading text, and logged through the sanitizer:
   HTML comments, elements hidden by CSS / attributes (display:none, visibility:hidden,
   class="hidden", hidden, aria-hidden="true"), <template>, <noscript>.
2. Boilerplate is removed: <script>, <style>, the SharePoint suite bar, site header and
   navigation, breadcrumb, page-meta line, sidebar cards, cookie banner, footer.
   Only <main> is kept (fallback: <body>).
3. The content is walked in document order and split on h1/h2/h3 (header-based splitting);
   tables stay tables (rows + Markdown); h4+ titles are kept inline in the text.
"""
from __future__ import annotations

import re
import time
from pathlib import Path

from bs4 import BeautifulSoup, Comment, NavigableString, Tag

from .blocks import Block, Extraction, table_to_markdown
from .sanitizer import inspect_hidden

BOILERPLATE_SELECTORS = [
    "script", "style", "noscript", "template", "iframe", "form", "button", "svg",
    "nav", "header", "footer", "aside",
    ".suitebar", ".breadcrumb", ".pagemeta", ".sidebar", ".banner", "#cookie-banner",
    "[role=navigation]", "[role=banner]", "[role=contentinfo]",
]
HIDDEN_STYLE = re.compile(r"display\s*:\s*none|visibility\s*:\s*hidden|font-size\s*:\s*0|opacity\s*:\s*0(\.0+)?\s*(;|$)", re.I)
HEADINGS = {"h1": 1, "h2": 2, "h3": 3}
TEXT_TAGS = {"p", "li", "dt", "dd", "blockquote", "pre", "figcaption", "h4", "h5", "h6"}


def _visible_text(node) -> str:
    text = " ".join(node.get_text(" ", strip=True).split())
    return re.sub(r"\s+([,.)])", r"\1", text)          # "minimum , renouvelé" → "minimum, renouvelé"


def _words(b: Block) -> int:
    if b.kind == "table" and b.table:
        return sum(len(c.split()) for row in b.table for c in row)
    return len(b.text.split())


def _is_hidden(tag: Tag) -> bool:
    if tag.has_attr("hidden") or tag.get("aria-hidden") == "true":
        return True
    if HIDDEN_STYLE.search(tag.get("style", "")):
        return True
    return any(c in ("hidden", "sr-only", "visually-hidden", "d-none") for c in tag.get("class", []))


def extract_html(path: Path, source_id: str, fallback_title: str) -> Extraction:
    t0 = time.perf_counter()
    soup = BeautifulSoup(path.read_text(encoding="utf-8"), "lxml")
    body = soup.body or soup
    # baseline = words a naive extractor would read (all text nodes except script/style)
    raw_len = len(" ".join(t for t in body.find_all(string=True)
                           if not isinstance(t, Comment) and t.parent.name not in ("script", "style")).split())
    title = soup.title.get_text(strip=True).split(" — ")[0] if soup.title else fallback_title

    hidden = []
    # 1) comments
    for c in body.find_all(string=lambda s: isinstance(s, Comment)):
        f = inspect_hidden(str(c), where="html_comment")
        if f:
            hidden.append(f)
        c.extract()
    # 2) hidden elements
    for tag in list(body.find_all(True)):
        if tag.parent is not None and _is_hidden(tag):      # parent None = already removed with an ancestor
            f = inspect_hidden(_visible_text(tag), where="hidden_element")
            if f:
                hidden.append(f)
            tag.decompose()
    # 3) boilerplate
    for sel in BOILERPLATE_SELECTORS:
        for tag in body.select(sel):
            tag.decompose()
    root = body.find("main") or body

    # 4) walk in order, split on h1/h2/h3
    blocks: list[Block] = []
    path_: list[str] = []
    consumed: set[int] = set()

    def under_consumed(t: Tag) -> bool:
        return any(id(p) in consumed for p in t.parents)

    for el in root.descendants:
        if not isinstance(el, Tag) or under_consumed(el):
            continue
        name = el.name
        if name in HEADINGS:
            level = HEADINGS[name]
            text = _visible_text(el)
            if level == 1:                       # h1 = page title, sections start at h2
                title, path_ = text or title, []
            else:
                path_ = path_[: level - 2] + [text]
            consumed.add(id(el))
            continue
        if name == "table":
            rows = [[_visible_text(c) for c in tr.find_all(["th", "td"])] for tr in el.find_all("tr")]
            md = table_to_markdown(rows)
            if md:
                blocks.append(Block(kind="table", text=md, section=list(path_), table=rows, content_type="table"))
            consumed.add(id(el))
            continue
        if name in TEXT_TAGS:
            text = _visible_text(el)
            if text:
                if name == "li":
                    text = "- " + text
                elif name in ("h4", "h5", "h6"):
                    text = text + " :"
                blocks.append(Block(kind="text", text=text, section=list(path_)))
            consumed.add(id(el))
            continue
        if name == "div":   # loose text directly inside a div (e.g. the 'archived' notice)
            direct = " ".join(s.strip() for s in el.children if isinstance(s, NavigableString) and s.strip())
            if direct and not el.find(list(TEXT_TAGS) + ["table"] + list(HEADINGS)):
                blocks.append(Block(kind="text", text=_visible_text(el), section=list(path_)))
                consumed.add(id(el))

    # merge consecutive list items / paragraphs of the same section into paragraphs
    merged: list[Block] = []
    for b in blocks:
        if (merged and b.kind == "text" and merged[-1].kind == "text" and merged[-1].section == b.section
                and (b.text.startswith("- ") or merged[-1].text.endswith(":"))):
            merged[-1].text += "\n" + b.text
        else:
            merged.append(b)

    kept_len = (sum(_words(b) for b in merged) + len(title.split())
                + sum(len(p.split()) for p in {" > ".join(b.section) for b in merged}))
    stats = {
        "words_raw": raw_len,
        "words_kept": kept_len,
        "boilerplate_ratio": round(1 - kept_len / max(1, raw_len), 4),
        "n_sections": len({tuple(b.section) for b in merged}),
        "n_tables": sum(b.kind == "table" for b in merged),
        "hidden_removed": len(hidden),
        "seconds": round(time.perf_counter() - t0, 4),
    }
    return Extraction(source_id=source_id, title=title, blocks=merged, hidden=hidden, stats=stats)


def html_locator(block: Block) -> str:
    return "§ " + block.section_label if block.section else "page"
