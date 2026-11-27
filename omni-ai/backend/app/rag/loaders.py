"""Document loading: PDF / DOCX / TXT / images -> list of Page(text). Scanned pages fall back to OCR."""
import logging
from dataclasses import dataclass, field
from pathlib import Path

from app.rag.ocr import OCRUnavailable, ocr_image

log = logging.getLogger("omniai.loader")

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".png", ".jpg", ".jpeg"}
MIN_TEXT_CHARS = 25  # a PDF page with less text than this is treated as "scanned"


@dataclass
class Page:
    number: int
    text: str
    ocr: bool = False


@dataclass
class LoadResult:
    pages: list[Page]
    warnings: list[str] = field(default_factory=list)

    @property
    def ocr_pages(self) -> int:
        return sum(p.ocr for p in self.pages)


def _load_txt(path: Path) -> LoadResult:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            return LoadResult([Page(1, raw.decode(enc))])
        except UnicodeDecodeError:
            continue
    return LoadResult([Page(1, raw.decode("utf-8", errors="replace"))])


def _load_docx(path: Path) -> LoadResult:
    import docx

    d = docx.Document(str(path))
    parts = [p.text for p in d.paragraphs if p.text.strip()]
    for table in d.tables:
        for row in table.rows:
            parts.append(" | ".join(c.text.strip() for c in row.cells))
    return LoadResult([Page(1, "\n".join(parts))])


def _load_image(path: Path, ocr: bool) -> LoadResult:
    from PIL import Image

    if not ocr:
        return LoadResult([], ["Image uploaded but OCR is switched off."])
    try:
        text = ocr_image(Image.open(path))
    except OCRUnavailable as exc:
        return LoadResult([], [str(exc)])
    return LoadResult([Page(1, text, ocr=True)])


def _load_pdf(path: Path, ocr: bool) -> LoadResult:
    from pypdf import PdfReader

    try:
        reader = PdfReader(str(path))
        if reader.is_encrypted:
            raise ValueError("PDF is password protected.")
    except Exception as exc:  # noqa: BLE001
        raise ValueError(f"Cannot read PDF: {exc}") from exc

    pages: list[Page] = []
    warnings: list[str] = []
    pdfium_doc = None
    for i, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        used_ocr = False
        if len(text) < MIN_TEXT_CHARS and ocr:
            try:
                if pdfium_doc is None:
                    import pypdfium2 as pdfium

                    pdfium_doc = pdfium.PdfDocument(str(path))
                image = pdfium_doc[i].render(scale=2).to_pil()  # render page -> picture
                text = ocr_image(image).strip()
                used_ocr = True
            except OCRUnavailable as exc:
                warnings.append(f"Page {i + 1} looks scanned: {exc}")
            except Exception as exc:  # noqa: BLE001
                warnings.append(f"OCR failed on page {i + 1}: {exc}")
        if text:
            pages.append(Page(i + 1, text, used_ocr))
    if not pages:
        warnings.append("No text found in this PDF.")
    return LoadResult(pages, warnings)


def load_file(path: str | Path, ocr: bool = True) -> LoadResult:
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file type: {ext}")
    if ext in (".txt", ".md"):
        return _load_txt(path)
    if ext == ".docx":
        return _load_docx(path)
    if ext == ".pdf":
        return _load_pdf(path, ocr)
    return _load_image(path, ocr)
