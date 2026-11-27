"""OCR for scanned pages/images. Tries RapidOCR (pip-only, runs on CPU via ONNX), then Tesseract."""
import logging

log = logging.getLogger("omniai.ocr")


class OCRUnavailable(RuntimeError):
    pass


_engine = None


def _get_rapid():
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


def ocr_image(image) -> str:
    """image: PIL.Image -> recognised text (lines joined by newline, top-to-bottom)."""
    try:
        import numpy as np

        result, _ = _get_rapid()(np.array(image.convert("RGB")))
        if not result:
            return ""
        # each item: [box, text, confidence]; sort by top-left y then x for reading order
        items = sorted(result, key=lambda r: (round(r[0][0][1] / 12), r[0][0][0]))
        return "\n".join(r[1] for r in items)
    except ImportError:
        pass
    try:
        import pytesseract

        return pytesseract.image_to_string(image)
    except Exception as exc:  # noqa: BLE001
        raise OCRUnavailable(
            "No OCR engine available. Run: pip install rapidocr-onnxruntime (or install Tesseract)."
        ) from exc
