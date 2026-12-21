"""Markdown -> clean text -> heading-aware chunks.

Each page is split at its headings, so a chunk never mixes two sections, and each chunk records its heading path
("Travel > Booking > Rental cars"). Long sections are split into windows of whole paragraphs (or sentences, for a very
long paragraph) with a small overlap. The text that gets embedded is prefixed with the page title and heading path,
so a chunk like "Submit it within 5 days" still says what it is about.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

_FRONT_MATTER = re.compile(r"\A---\s*\n(.*?)\n---\s*\n", re.S)
_PAGE_LINK = re.compile(r"\{%-?\s*(?:page|link)\s+[\"']([^\"']+)[\"']\s*-?%\}")
_COMMENT_BLOCK = re.compile(r"\{%-?\s*comment\s*-?%\}.*?\{%-?\s*endcomment\s*-?%\}", re.S)
_SLACK = re.compile(r"\{%-?\s*slack_channel\s+[\"']([^\"']+)[\"'][^%]*%\}")
_TEMPLATE = re.compile(r"\{%.*?%\}|\{\{.*?\}\}|\{#.*?#\}", re.S)
_HTML_COMMENT = re.compile(r"<!--.*?-->", re.S)
_HTML_TAG = re.compile(r"</?[a-zA-Z][^>]*>")
_LINK = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


@dataclass
class Chunk:
    id: str
    doc: str            # source path, e.g. "travel/booking.md"
    title: str
    section: str        # heading path within the page
    text: str
    url: str = ""
    meta: dict = field(default_factory=dict)
    context: str = ""   # Contextual Retrieval: an LLM-written sentence or two situating the chunk in its page

    @property
    def embed_text(self) -> str:
        """What gets embedded and BM25-indexed: heading path, then the chunk's context (if any), then its text."""
        head = self.title if not self.section else f"{self.title} > {self.section}"
        if self.context:
            return f"{head}\n\n{self.context}\n\n{self.text}"
        return f"{head}\n\n{self.text}"

    def to_dict(self) -> dict:
        return asdict(self)


def words(text: str) -> int:
    return len(text.split())


def clean_markdown(body: str) -> str:
    body = _HTML_COMMENT.sub("", body)
    body = _COMMENT_BLOCK.sub("", body)         # {% comment %}...{% endcomment %} is not page text
    body = _SLACK.sub(r"#\1", body)            # {% slack_channel "acquisitions" %} -> #acquisitions
    body = _PAGE_LINK.sub(r"\1", body)          # keep the target of {% page "/x/" %} links
    body = _TEMPLATE.sub("", body)              # drop includes and other template tags
    body = _LINK.sub(r"\1", body)               # [text](url) -> text
    body = _HTML_TAG.sub("", body)
    body = re.sub(r"(\*\*|__)(.+?)\1", r"\2", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def parse_page(raw: str) -> tuple[dict, str]:
    m = _FRONT_MATTER.match(raw)
    if not m:
        return {}, raw
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError:
        meta = {}
    return (meta if isinstance(meta, dict) else {}), raw[m.end():]


def sections(body: str) -> list[tuple[list[str], str]]:
    """Split markdown at headings (ignoring '#' lines inside code fences). Returns (heading path, text) pairs."""
    path: list[tuple[int, str]] = []
    out: list[tuple[list[str], str]] = []
    buf: list[str] = []
    in_fence = False

    def flush():
        text = "\n".join(buf).strip()
        if text:
            out.append(([h for _, h in path], text))
        buf.clear()

    for line in body.splitlines():
        if _FENCE.match(line):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            path = [(lv, t) for lv, t in path if lv < level] + [(level, title)]
        else:
            buf.append(line)
    flush()
    return out


def _units(text: str, max_words: int) -> list[str]:
    """Paragraphs, with any paragraph longer than max_words split into sentences (and those into word windows)."""
    units: list[str] = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if words(para) <= max_words:
            units.append(para)
            continue
        for sent in _SENTENCE.split(para):
            w = sent.split()
            units.extend(" ".join(w[i:i + max_words]) for i in range(0, len(w), max_words))
    return units


def window(text: str, max_words: int = 300, overlap_words: int = 50) -> list[str]:
    units = _units(text, max_words)
    chunks: list[str] = []
    cur: list[str] = []
    for u in units:
        if cur and words("\n\n".join(cur + [u])) > max_words:
            chunks.append("\n\n".join(cur))
            # carry trailing units (up to overlap_words) into the next chunk
            tail: list[str] = []
            for prev in reversed(cur):
                if words("\n\n".join([prev] + tail)) > overlap_words:
                    break
                tail.insert(0, prev)
            cur = tail
        cur.append(u)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def chunk_page(raw: str, doc: str, url: str = "", max_words: int = 300, overlap_words: int = 50,
               min_words: int = 25) -> list[Chunk]:
    meta, body = parse_page(raw)
    title = str(meta.get("title") or Path(doc).stem.replace("-", " ").capitalize())
    out: list[Chunk] = []
    pending: tuple[list[str], str] | None = None  # tiny sections are merged into the next one
    for heads, text in sections(body):
        text = clean_markdown(text)
        if not text:
            continue
        if pending:
            heads, text = pending[0] or heads, pending[1] + "\n\n" + text
            pending = None
        if words(text) < min_words:
            pending = (heads, text)
            continue
        for piece in window(text, max_words, overlap_words):
            out.append(Chunk(id=f"{doc}#{len(out)}", doc=doc, title=title, section=" > ".join(heads), text=piece, url=url))
    if pending and words(pending[1]) >= 3:
        out.append(Chunk(id=f"{doc}#{len(out)}", doc=doc, title=title, section=" > ".join(pending[0]),
                         text=pending[1], url=url))
    return out


def page_text(raw: str, doc: str) -> str:
    """The whole page as clean text (title + body): the document a chunk is situated in for Contextual Retrieval."""
    meta, body = parse_page(raw)
    title = str(meta.get("title") or Path(doc).stem.replace("-", " ").capitalize())
    return f"# {title}\n\n{clean_markdown(body)}"


def load_pages(root: Path) -> dict[str, str]:
    """doc path -> clean page text, for every .md file under root."""
    return {p.relative_to(root).as_posix(): page_text(p.read_text(encoding="utf-8", errors="replace"),
                                                      p.relative_to(root).as_posix())
            for p in sorted(root.rglob("*.md"))}


def chunk_directory(root: Path, url_template: str = "", **kw) -> list[Chunk]:
    """Chunk every .md file under root (sorted, so chunk ids are stable). url_template may contain {path}."""
    chunks: list[Chunk] = []
    for path in sorted(root.rglob("*.md")):
        rel = path.relative_to(root).as_posix()
        url = url_template.format(path=rel) if url_template else ""
        chunks.extend(chunk_page(path.read_text(encoding="utf-8", errors="replace"), rel, url, **kw))
    return chunks
