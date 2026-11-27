"""Text cleaning: fix PDF/OCR artefacts BEFORE chunking (garbage in = garbage out)."""
import re
import unicodedata
from collections import Counter

from app.rag.loaders import Page


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)              # ligatures, fancy quotes, nbsp
    text = text.replace("\x00", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)             # "exam-\nple" -> "example"
    text = re.sub(r"[ \t]+", " ", text)                      # collapse spaces/tabs
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text) if text.count("\n\n") > 2 else text  # soft line wraps
    text = re.sub(r"\n{3,}", "\n\n", text)                   # many blank lines -> one
    lines = [ln.strip() for ln in text.split("\n")]
    lines = [ln for ln in lines if not re.fullmatch(r"(page\s*)?\d{1,4}(\s*(/|of)\s*\d{1,4})?", ln, re.I)]
    return "\n".join(lines).strip()


def clean_pages(pages: list[Page]) -> list[Page]:
    """Clean each page and drop headers/footers repeated on most pages of a long document."""
    repeated: set[str] = set()
    if len(pages) >= 4:
        counts: Counter[str] = Counter()
        for p in pages:
            ls = [ln.strip() for ln in p.text.split("\n") if ln.strip()]
            counts.update(set(ls[:2] + ls[-2:]))  # first/last lines only
        repeated = {ln for ln, c in counts.items() if c >= 0.6 * len(pages) and len(ln) < 100}
    out = []
    for p in pages:
        kept = "\n".join(ln for ln in p.text.split("\n") if ln.strip() not in repeated)
        cleaned = clean_text(kept)
        if cleaned:
            out.append(Page(p.number, cleaned, p.ocr))
    return out
