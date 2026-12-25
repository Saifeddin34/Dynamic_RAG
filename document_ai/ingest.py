"""Part 1: parse files into pages of text. Scanned pages/images go through the VLM."""
from pathlib import Path
import io
import fitz                      # PyMuPDF
from docx import Document
from PIL import Image
import config
from generation import llm

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}


def analyze(path):
    """Tiny rule-based 'analyzer': decide how to read the file."""
    ext = Path(path).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    if ext == ".docx":
        return "docx"
    if ext in {".txt", ".md"}:
        return "text"
    if ext in IMAGE_EXT:
        return "image"
    raise ValueError(f"Unsupported file type: {ext}")


def _pdf_pages(path):
    pages = []
    with fitz.open(path) as pdf:
        for i, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if len(text) < config.MIN_PAGE_CHARS:           # probably a scan
                pix = page.get_pixmap(dpi=130)
                img = Image.open(io.BytesIO(pix.tobytes("png")))
                text = llm.read_image(img)
            pages.append({"page": i, "text": text})
    return pages


def load_document(path):
    kind = analyze(path)
    if kind == "pdf":
        return _pdf_pages(path)
    if kind == "docx":
        text = "\n".join(p.text for p in Document(path).paragraphs)
        return [{"page": 1, "text": text}]
    if kind == "text":
        return [{"page": 1, "text": Path(path).read_text(encoding="utf-8", errors="ignore")}]
    return [{"page": 1, "text": llm.read_image(Image.open(path))}]
