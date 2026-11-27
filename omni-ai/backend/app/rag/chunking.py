"""Chunking strategies, written from scratch so you can see exactly what a framework does for you."""
import re
from dataclasses import dataclass

from app.rag.loaders import Page

STRATEGIES = {
    "fixed": "Fixed-size windows (simple, may cut sentences)",
    "recursive": "Recursive: paragraph -> line -> sentence -> word (best default)",
    "sentence": "Sentence-based: never cuts a sentence",
    "paragraph": "Paragraph-based: keeps natural paragraphs together",
}


@dataclass
class Chunk:
    text: str
    page: int
    index: int = 0


def _word_tail(text: str, n: int) -> str:
    """Last ~n chars of text, starting on a word boundary (used for overlap)."""
    if n <= 0 or not text:
        return ""
    tail = text[-n:]
    return tail[tail.find(" ") + 1:] if " " in tail else tail


# ---------- 1. fixed ----------
def fixed_chunks(text: str, size: int, overlap: int) -> list[str]:
    out, start, n = [], 0, len(text)
    step_min = max(1, size - overlap)
    while start < n:
        end = min(start + size, n)
        if end < n:  # don't cut a word in half: back up to the last space
            space = text.rfind(" ", start + size // 2, end)
            if space != -1:
                end = space
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= n:
            break
        start = end - overlap if end - overlap > start else end  # always move forward
    return out


# ---------- 2. recursive ----------
_SEPARATORS = ["\n\n", "\n", ". ", " "]


def recursive_chunks(text: str, size: int, overlap: int, seps: list[str] | None = None) -> list[str]:
    seps = _SEPARATORS if seps is None else seps
    if len(text) <= size:
        return [text.strip()] if text.strip() else []
    sep = next((s for s in seps if s in text), None)
    if sep is None:
        return fixed_chunks(text, size, overlap)
    rest = seps[seps.index(sep) + 1:]
    pieces: list[str] = []
    for part in text.split(sep):
        if not part.strip():
            continue
        pieces.extend(recursive_chunks(part, size, overlap, rest) if len(part) > size else [part])

    chunks, cur = [], ""
    for p in pieces:
        cand = f"{cur}{sep}{p}" if cur else p
        if len(cand) <= size:
            cur = cand
            continue
        if cur:
            chunks.append(cur.strip())
        tail = _word_tail(cur, overlap)
        cur = f"{tail}{sep}{p}" if tail and len(tail) + len(sep) + len(p) <= size else p
    if cur.strip():
        chunks.append(cur.strip())
    return chunks


# ---------- 3. sentence ----------
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def sentence_chunks(text: str, size: int, overlap: int) -> list[str]:
    sentences = [s.strip() for s in _SENT_SPLIT.split(text.replace("\n", " ")) if s.strip()]
    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for s in sentences:
        if len(s) > size:  # a monster sentence: fall back to word-safe windows
            if cur:
                chunks.append(" ".join(cur))
                cur, cur_len = [], 0
            chunks.extend(fixed_chunks(s, size, overlap))
            continue
        if cur_len + len(s) + 1 > size and cur:
            chunks.append(" ".join(cur))
            keep: list[str] = []  # overlap = trailing sentences that fit in `overlap` chars
            total = 0
            for prev in reversed(cur):
                if total + len(prev) > overlap:
                    break
                keep.insert(0, prev)
                total += len(prev) + 1
            cur, cur_len = keep, total
        cur.append(s)
        cur_len += len(s) + 1
    if cur:
        chunks.append(" ".join(cur))
    return chunks


# ---------- 4. paragraph ----------
def paragraph_chunks(text: str, size: int, overlap: int) -> list[str]:
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        if len(p) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.extend(recursive_chunks(p, size, overlap))
        elif len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            chunks.append(cur)
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


_FUNCS = {
    "fixed": fixed_chunks,
    "recursive": recursive_chunks,
    "sentence": sentence_chunks,
    "paragraph": paragraph_chunks,
}


def chunk_text(text: str, strategy: str = "recursive", size: int = 800, overlap: int = 120) -> list[str]:
    if strategy not in _FUNCS:
        raise ValueError(f"Unknown strategy '{strategy}'. Use one of {list(_FUNCS)}")
    overlap = max(0, min(overlap, size // 2))
    return [c for c in _FUNCS[strategy](text, size, overlap) if c.strip()]


def chunk_pages(pages: list[Page], strategy: str = "recursive", size: int = 800, overlap: int = 120) -> list[Chunk]:
    """Chunk each page separately so every chunk knows its exact page number (for citations)."""
    chunks: list[Chunk] = []
    for page in pages:
        for piece in chunk_text(page.text, strategy, size, overlap):
            chunks.append(Chunk(text=piece, page=page.number, index=len(chunks)))
    return chunks
