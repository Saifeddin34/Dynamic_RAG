"""Image -> text. Default backend is Tesseract (no model download); Qwen is optional."""
import os
import shutil
from pathlib import Path

import config
from document_ai.errors import DocumentError
from document_ai.preprocess import preprocess

BACKEND = os.environ.get("OCR_BACKEND") or getattr(config, "OCR_BACKEND", "tesseract")
LANGS = getattr(config, "OCR_LANGS", "ara+eng")
_WINDOWS_EXE = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")


def _tesseract(img, langs, psm=3):
    try:
        import pytesseract
    except ImportError as e:
        raise DocumentError("OCR needs pytesseract: pip install pytesseract") from e
    if not shutil.which("tesseract") and _WINDOWS_EXE.exists():
        pytesseract.pytesseract.tesseract_cmd = str(_WINDOWS_EXE)
    try:
        return pytesseract.image_to_string(img, lang=langs, config=f"--oem 1 --psm {psm}")
    except pytesseract.TesseractNotFoundError as e:
        raise DocumentError("Tesseract is not installed (see document_ai/GUIDE.md).") from e
    except pytesseract.TesseractError as e:
        raise DocumentError(f"Tesseract failed (is the '{langs}' language data installed?): {e}") from e


def _mostly_latin(text):
    arabic = sum("\u0600" <= c <= "\u06ff" for c in text)
    latin = sum(c.isascii() and c.isalpha() for c in text)
    return latin > 2 * arabic


def read_image(img, backend=None, langs=None, clean=True):
    backend = backend or BACKEND
    if backend == "qwen":
        from generation import llm              # imported only here: needs torch + the model
        return llm.read_image(img)
    if backend != "tesseract":
        raise ValueError(f"Unknown OCR backend: {backend}")
    img = preprocess(img) if clean else img
    used = langs or LANGS
    text = _tesseract(img, used)
    # With Arabic listed first Tesseract orders columns right to left: redo mostly-Latin pages
    if not langs and used == "ara+eng" and _mostly_latin(text):
        used = "eng+ara"
        text = _tesseract(img, used)
    if not text.strip():                        # a single word or line: page layout analysis finds nothing
        text = _tesseract(img, used, psm=6)
    # drop invisible direction marks that Tesseract adds around Arabic text
    return text.translate({ord(c): None for c in "\u200e\u200f\u202a\u202b\u202c"}).strip()
