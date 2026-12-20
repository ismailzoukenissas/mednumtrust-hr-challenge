"""Two chunking strategies, compared on the retrieval benchmark (step 3).

* ``header``  — structure-aware: one chunk per section (PDF numbered section / HTML h2>h3 path).
  Tables stay whole inside their section. The chunk starts with a context header
  "<document title> — <section path>" so that a chunk is self-explanatory.
  Sections longer than MAX_WORDS are split on block, then sentence, boundaries.
* ``fixed``   — baseline: the document text is cut into windows of SIZE words with OVERLAP
  words, ignoring structure (tables and sections can be cut in the middle).
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from .blocks import Block, Extraction

MAX_WORDS = 250
FIXED_SIZE = 120
FIXED_OVERLAP = 20
_SENT = re.compile(r"(?<=[.!?])\s+")
_TOK = re.compile(r"\w+|[^\w\s]")


@dataclass
class Chunk:
    source_id: str
    strategy: str
    position: int
    page: int | None
    section_path: str
    locator: str
    content: str
    content_type: str = "text"
    injection_flag: bool = False
    injection_details: list | None = None

    @property
    def n_tokens(self) -> int:
        return len(_TOK.findall(self.content))

    @property
    def key(self) -> str:
        return f"{self.source_id}#{self.strategy}#{self.position}"

    @property
    def sha(self) -> str:
        return hashlib.sha256(self.content.encode("utf-8")).hexdigest()[:16]


def _group_sections(blocks: list[Block]) -> list[list[Block]]:
    groups: list[list[Block]] = []
    for b in blocks:
        if groups and groups[-1][-1].section == b.section and (groups[-1][-1].page == b.page or b.page is None
                                                               or groups[-1][-1].page is None):
            groups[-1].append(b)
        else:
            groups.append([b])
    return groups


def _split_long(blocks: list[Block]) -> list[list[Block]]:
    """Split a section on block boundaries (then sentences) so that each part ≤ MAX_WORDS."""
    parts, cur, n = [], [], 0
    for b in blocks:
        w = len(b.text.split())
        if b.kind == "text" and w > MAX_WORDS:
            sentences = _SENT.split(b.text)
            for s in sentences:
                sw = len(s.split())
                if cur and n + sw > MAX_WORDS:
                    parts.append(cur)
                    cur, n = [], 0
                cur.append(Block(kind="text", text=s, page=b.page, section=b.section, content_type=b.content_type))
                n += sw
            continue
        if cur and n + w > MAX_WORDS:
            parts.append(cur)
            cur, n = [], 0
        cur.append(b)
        n += w
    if cur:
        parts.append(cur)
    return parts


def chunk_header(ex: Extraction, locator_fn, flags: dict[int, list]) -> list[Chunk]:
    chunks: list[Chunk] = []
    for group in _group_sections(ex.blocks):
        for part in _split_long(group):
            first = part[0]
            label = first.section_label
            head = f"{ex.title} — {label}" if label else ex.title
            body = "\n\n".join(b.text for b in part)
            found = [f for b in part for f in flags.get(id(b), [])]
            kinds = {b.content_type for b in part}
            chunks.append(Chunk(
                source_id=ex.source_id, strategy="header", position=len(chunks), page=first.page,
                section_path=label, locator=locator_fn(first), content=f"{head}\n\n{body}",
                content_type=(kinds.pop() if len(kinds) == 1 else "mixed"),
                injection_flag=bool(found), injection_details=found or None))
    return chunks


def chunk_fixed(ex: Extraction, locator_fn, flags: dict[int, list]) -> list[Chunk]:
    words: list[tuple[str, Block]] = []
    for b in ex.blocks:
        words += [(w, b) for w in b.text.split()]
    chunks: list[Chunk] = []
    step = FIXED_SIZE - FIXED_OVERLAP
    for start in range(0, max(1, len(words)), step):
        window = words[start:start + FIXED_SIZE]
        if not window:
            break
        first = window[0][1]
        blocks_in = {id(b): b for _, b in window}
        found = [f for bid in blocks_in for f in flags.get(bid, [])]
        chunks.append(Chunk(
            source_id=ex.source_id, strategy="fixed", position=len(chunks), page=first.page,
            section_path=first.section_label, locator=locator_fn(first),
            content=" ".join(w for w, _ in window), content_type=first.content_type,
            injection_flag=bool(found), injection_details=found or None))
        if start + FIXED_SIZE >= len(words):
            break
    return chunks


def _units(ex: Extraction) -> list[tuple[str, Block]]:
    """Sentences of text blocks (also split on line breaks: list items); a table stays one unit."""
    units = []
    for b in ex.blocks:
        if b.kind == "table":
            units.append((b.text, b))
            continue
        for line in b.text.split("\n"):
            units += [(s.strip(), b) for s in _SENT.split(line) if s.strip()]
    return units


def chunk_semantic(ex: Extraction, locator_fn, flags: dict[int, list], embed_fn, percentile: float = 25,
                   strategy: str = "semantic") -> list[Chunk]:
    """Semantic chunking (benchmark only, not used by the ingestion): consecutive units are
    embedded, and a chunk ends where the cosine similarity between two neighbours falls below the
    document's `percentile` of neighbour similarities (percentile breakpoint), or at MAX_WORDS.
    Structure is ignored; the chunk is prefixed with the document title only."""
    units = _units(ex)
    if not units:
        return []
    vecs = embed_fn([u for u, _ in units])
    sims = [float(vecs[i] @ vecs[i + 1]) for i in range(len(units) - 1)]
    cut = sorted(sims)[max(0, int(len(sims) * percentile / 100) - 1)] if sims else 1.0
    groups, cur, n = [], [], 0
    for i, (u, b) in enumerate(units):
        w = len(u.split())
        if cur and (n + w > MAX_WORDS or sims[i - 1] <= cut):
            groups.append(cur)
            cur, n = [], 0
        cur.append((u, b))
        n += w
    groups.append(cur)
    chunks = []
    for g in groups:
        first = g[0][1]
        blocks_in = {id(b): b for _, b in g}
        found = [f for bid in blocks_in for f in flags.get(bid, [])]
        kinds = {b.content_type for b in blocks_in.values()}
        chunks.append(Chunk(
            source_id=ex.source_id, strategy=strategy, position=len(chunks), page=first.page,
            section_path=first.section_label, locator=locator_fn(first),
            content=f"{ex.title}\n\n" + " ".join(u for u, _ in g),
            content_type=(kinds.pop() if len(kinds) == 1 else "mixed"),
            injection_flag=bool(found), injection_details=found or None))
    return chunks


STRATEGIES = {"header": chunk_header, "fixed": chunk_fixed}   # chunk_semantic: benchmark only (step 3)
