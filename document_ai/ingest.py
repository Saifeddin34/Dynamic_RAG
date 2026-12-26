"""Part 1: parse files into pages of text:  [{"page": 1, "text": "..."}].

Try one file without any model:   python -m document_ai.ingest path/to/file
"""
import io
import re
import sys
from pathlib import Path

import fitz                      # PyMuPDF
from docx import Document
from docx.table import Table
from PIL import Image

import config
from document_ai import ocr
from document_ai.errors import DocumentError
from document_ai.grid import find_grids, is_number
from document_ai.tables import table_to_text

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
OCR_DPI = getattr(config, "OCR_DPI", 200)
MIN_IMAGE_AREA = 0.05      # pictures smaller than 5% of the page (logos, icons) are not read
SCAN_AREA = 0.7            # a picture this big with little text = scan with a header/stamp
SCAN_MAX_CHARS = 200
MIN_DOCX_IMAGE_SIDE = 200  # pixels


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
    raise DocumentError(f"Unsupported file type: {ext or '(none)'}")


def _clean(text):
    """Some PDFs store spaces as control characters; the chunker would treat them as line breaks."""
    return re.sub(r"[\x00-\x08\x0b-\x1f\x7f\xa0]", " ", text.replace("\r\n", "\n"))


def _simple_table(rows):
    """Only a plain grid can be rewritten safely; merged or stacked cells would get wrong labels."""
    if len(rows) < 2 or len(rows[0]) < 2:
        return False
    header = rows[0]
    if any(c is None for c in header) or not all(c.strip() for c in header[1:]):
        return False
    for c in (c or "" for r in rows for c in r):
        words = c.split()
        if c.count("\n") > 3 or (len(words) > 1 and all(is_number(w) for w in words)):
            return False                        # several values glued into one cell
    return True


# ---------------------------------------------------------------- PDF
def _render(page, clip=None):
    pix = page.get_pixmap(dpi=OCR_DPI, clip=clip)
    return Image.open(io.BytesIO(pix.tobytes("png")))


def _lines_of_words(page):
    """The page's text lines in reading order, each a list of (x0, y0, x1, y1, word)."""
    lines = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            words, cur = [], []
            for c in [c for span in line["spans"] for c in span["chars"]] + [None]:
                if c is not None and _clean(c["c"]).strip():
                    cur.append(c)
                elif cur:
                    box = fitz.Rect(cur[0]["bbox"])
                    for x in cur[1:]:
                        box |= fitz.Rect(x["bbox"])
                    words.append((*box, "".join(x["c"] for x in cur)))
                    cur = []
            if words:
                lines.append(words)
    return lines


def _text_and_tables(page):
    """Page text in reading order, with tables rewritten row by row (not repeated as loose text)."""
    tables = []
    for t in page.find_tables().tables:
        rows = [[None if c is None else _clean(c) for c in r] for r in t.extract()]
        # drop spacer columns that hold nothing at all
        keep = [i for i in range(len(rows[0]) if rows else 0) if any((r[i] or "").strip() for r in rows)]
        rows = [[r[i] for i in keep] for r in rows]
        text = table_to_text(rows) if _simple_table(rows) else ""
        if text:
            tables.append((fitz.Rect(t.bbox), text))

    lines = _lines_of_words(page)

    def in_table(w):
        center = fitz.Point((w[0] + w[2]) / 2, (w[1] + w[3]) / 2)
        return next((i for i, (r, _) in enumerate(tables) if center in r), None)

    grids = find_grids([w for line in lines for w in line if in_table(w) is None])
    if not tables and not grids:
        return _clean(page.get_text()).strip()

    owner = {w: ("grid", i) for i, (_, words) in enumerate(grids) for w in words}
    out, written = [], set()
    for line in lines:
        rest = []
        for w in line:
            table = in_table(w)
            key = ("table", table) if table is not None else owner.get(w)
            if key is None:
                rest.append(w[4])
            elif key not in written:                   # the whole table goes where it starts
                written.add(key)
                if rest:
                    out.append(" ".join(rest))
                    rest = []
                kind, i = key
                out.append(tables[i][1] if kind == "table" else grids[i][0])
        if rest:
            out.append(" ".join(rest))
    return "\n".join(out)


def _image_areas(page):
    """Visible picture rectangles that are big enough to contain text."""
    areas = []
    for info in page.get_image_info():
        r = (fitz.Rect(info["bbox"]) * page.rotation_matrix) & page.rect
        if not r.is_empty and r.get_area() >= MIN_IMAGE_AREA * page.rect.get_area():
            if r not in areas:
                areas.append(r)
    return areas


def _pdf_page(page):
    """Returns (text, how). how = text | ocr | mixed | empty."""
    text = _text_and_tables(page)
    images = _image_areas(page)
    broken = text.count("\ufffd") > 0.1 * max(len(text), 1)      # unreadable font encoding
    scan = len(text) < SCAN_MAX_CHARS and any(r.get_area() >= SCAN_AREA * page.rect.get_area() for r in images)
    short = len(text) < config.MIN_PAGE_CHARS

    if broken or scan or (short and (images or page.get_drawings())):
        found = ocr.read_image(_render(page))
        # keep the typed text if OCR finds less than what was already there
        return (found, "ocr") if broken or len(found) > len(text) else (text, "text")
    # mixed page: typed text plus pictures that may hold text of their own
    # (a full-page picture behind long text is an already-searchable scan: skip it)
    extra = [ocr.read_image(_render(page, clip=r)) for r in images
             if r.get_area() < SCAN_AREA * page.rect.get_area()]
    extra = [t for t in extra if len(t) >= 10]
    if extra:
        return "\n".join([text] + extra).strip(), "mixed"
    return text, "text" if text else "empty"


def _pdf_pages(path, password):
    try:
        pdf = fitz.open(path)
    except Exception as e:
        raise DocumentError(f"{Path(path).name}: the PDF is damaged or not really a PDF.") from e
    with pdf:
        if not pdf.is_pdf:
            raise DocumentError(f"{Path(path).name}: the PDF is damaged or not really a PDF.")
        if pdf.needs_pass and not (password and pdf.authenticate(password)):
            raise DocumentError(f"{Path(path).name}: the PDF is password protected "
                                + ("(wrong password)." if password else "(no password given)."))
        if pdf.page_count == 0:
            raise DocumentError(f"{Path(path).name}: the PDF has no readable pages.")
        pages, failed = [], []
        for i in range(pdf.page_count):
            try:
                text, how = _pdf_page(pdf[i])
            except DocumentError:
                raise                                   # e.g. Tesseract missing
            except Exception:
                failed.append(i + 1)                    # one bad page must not lose the file
                continue
            pages.append({"page": i + 1, "text": text, "method": how})
        if failed:
            print(f"Warning: {Path(path).name}: could not read pages {failed}", file=sys.stderr)
        if not pages:
            raise DocumentError(f"{Path(path).name}: no page could be read.")
    return pages


# ---------------------------------------------------------------- DOCX
def _docx_table(table):
    rows = []
    for row in table.rows:
        cells, seen = [], []
        for cell in row.cells:
            # a horizontally merged cell is returned once per column: write it once
            text = "" if cell._tc in seen else " ".join(_docx_blocks(cell))
            seen.append(cell._tc)
            cells.append(text)
        rows.append(cells)
    return table_to_text(rows)


def _docx_blocks(container):
    """Paragraphs and tables in the order they appear (also tables nested in cells)."""
    for block in container.iter_inner_content():
        text = _docx_table(block) if isinstance(block, Table) else block.text
        if text.strip():
            yield text


def _docx_pages(path):
    try:
        doc = Document(path)
    except Exception as e:
        raise DocumentError(f"{Path(path).name}: the DOCX is damaged or password protected.") from e
    parts = list(_docx_blocks(doc))
    for rel in doc.part.rels.values():                     # pictures inside the document
        if "image" not in rel.reltype or rel.is_external:
            continue
        try:
            img = Image.open(io.BytesIO(rel.target_part.blob))
            img.load()
        except Exception:
            continue                                        # e.g. EMF/WMF drawings
        if min(img.size) >= MIN_DOCX_IMAGE_SIDE:
            parts.append(ocr.read_image(img))
    return [{"page": 1, "text": "\n".join(p for p in parts if p)}]


# ---------------------------------------------------------------- text and images
def _read_text(path):
    data = Path(path).read_bytes()
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("cp1256", errors="replace")      # old Arabic Windows files


def _image_pages(path):
    try:
        img = Image.open(path)
        img.load()
    except Exception as e:
        raise DocumentError(f"{Path(path).name}: the image is damaged.") from e
    return [{"page": 1, "text": ocr.read_image(img)}]


def load_document(path, password=None):
    kind = analyze(path)
    if not Path(path).is_file():
        raise DocumentError(f"File not found: {path}")
    if Path(path).stat().st_size == 0:
        raise DocumentError(f"{Path(path).name}: the file is empty.")
    if kind == "pdf":
        return _pdf_pages(path, password)
    if kind == "docx":
        return _docx_pages(path)
    if kind == "text":
        return [{"page": 1, "text": _read_text(path)}]
    return _image_pages(path)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("Usage: python -m document_ai.ingest <file> [pdf password]")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")             # Arabic on a Windows console
    try:
        for p in load_document(*sys.argv[1:3]):
            print(f"----- page {p['page']} ({p.get('method', '-')}) -----\n{p['text']}")
    except DocumentError as e:
        sys.exit(f"Error: {e}")
