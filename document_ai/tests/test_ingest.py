"""Run:  python -m pytest document_ai/tests      (no model download needed)"""
import shutil

import fitz
import pytest
from docx import Document
from PIL import Image, ImageDraw
from rank_bm25 import BM25Okapi

from data_engineering.chunking import build_3tier_chunks
from document_ai.errors import DocumentError
from document_ai.ingest import load_document
from document_ai.ocr_eval import font

needs_ocr = pytest.mark.skipif(not shutil.which("tesseract"), reason="Tesseract not installed")
ROWS = [["Item", "Room", "Price"], ["Projector", "214", "350"], ["Printer", "108", "990"]]


def picture(text, size=(1000, 200)):
    img = Image.new("RGB", size, "white")
    ImageDraw.Draw(img).text((40, 70), text, font=font(48), fill="black")
    return img


def test_docx_table_value_is_searchable(tmp_path):
    d = Document()
    d.add_paragraph("Equipment list")
    t = d.add_table(rows=3, cols=3)
    for r, row in enumerate(ROWS):
        for c, v in enumerate(row):
            t.cell(r, c).text = v
    d.add_paragraph("End of the list.")
    d.save(tmp_path / "a.docx")
    text = load_document(tmp_path / "a.docx")[0]["text"]
    assert "Item: Printer; Room: 108; Price: 990." in text
    assert text.index("Equipment") < text.index("Printer") < text.index("End of")   # order kept
    docs = [c["text"] for c in build_3tier_chunks(text)]                            # member 2's chunker
    assert any("Printer" in x and "990" in x for x in docs)
    scores = BM25Okapi([x.lower().split() for x in docs]).get_scores(["printer;"])
    assert "990" in docs[scores.argmax()]


def test_docx_merged_cell_written_once(tmp_path):
    d = Document()
    t = d.add_table(rows=2, cols=2)
    t.cell(0, 0).merge(t.cell(0, 1)).text = "Title"
    t.cell(1, 0).text, t.cell(1, 1).text = "a", "b"
    d.save(tmp_path / "m.docx")
    assert load_document(tmp_path / "m.docx")[0]["text"].count("Title:") == 1


def test_pdf_table(tmp_path):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((60, 60), "Equipment list for the second floor of the building")
    for r, row in enumerate(ROWS):
        for c, v in enumerate(row):
            cell = fitz.Rect(60 + 120 * c, 90 + 30 * r, 180 + 120 * c, 120 + 30 * r)
            page.draw_rect(cell)
            page.insert_text((cell.x0 + 5, cell.y0 + 20), v)
    pdf.save(tmp_path / "t.pdf")
    text = load_document(tmp_path / "t.pdf")[0]["text"]
    assert "Item: Printer; Room: 108; Price: 990." in text
    assert text.count("990") == 1


@needs_ocr
def test_scanned_and_mixed_pages(tmp_path):
    picture("The secret code is 58213").save(tmp_path / "scan.png")
    pdf = fitz.open()
    pdf.new_page().insert_image(fitz.Rect(0, 0, 595, 842), stream=_page_png())
    mixed = pdf.new_page()
    mixed.insert_text((60, 60), "This typed paragraph is long enough to be real page text.")
    mixed.insert_image(fitz.Rect(60, 100, 535, 195), filename=str(tmp_path / "scan.png"))
    pdf.new_page()                                                   # blank page
    pdf.save(tmp_path / "s.pdf")
    pages = load_document(tmp_path / "s.pdf")
    assert [p["method"] for p in pages] == ["ocr", "mixed", "empty"]
    assert "58213" in pages[1]["text"] and "typed paragraph" in pages[1]["text"]
    assert "77031" in pages[0]["text"]


def _page_png():
    import io
    buf = io.BytesIO()
    picture("Scanned page number 77031", size=(1000, 1400)).save(buf, "PNG")
    return buf.getvalue()


@needs_ocr
def test_image_in_docx_and_transparent_png(tmp_path):
    img = picture("Invoice total 4821", size=(900, 260))
    img.save(tmp_path / "p.png")
    d = Document()
    d.add_picture(str(tmp_path / "p.png"))
    d.save(tmp_path / "p.docx")
    assert "4821" in load_document(tmp_path / "p.docx")[0]["text"]
    rgba = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(rgba).text((40, 70), "Locker 9364", font=font(48), fill=(0, 0, 0, 255))
    rgba.save(tmp_path / "t.png")
    assert "9364" in load_document(tmp_path / "t.png")[0]["text"]


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "cp1256"])
def test_arabic_text_encodings(tmp_path, encoding):
    (tmp_path / "a.txt").write_bytes("مرحبا بكم".encode(encoding))
    assert load_document(tmp_path / "a.txt")[0]["text"] == "مرحبا بكم"


@pytest.mark.parametrize("name,data", [("x.pdf", b"not a pdf"), ("x.docx", b"junk"),
                                       ("x.png", b"junk"), ("x.txt", b""), ("x.exe", b"a")])
def test_bad_files_raise_clear_error(tmp_path, name, data):
    (tmp_path / name).write_bytes(data)
    with pytest.raises(DocumentError):
        load_document(tmp_path / name)


def test_password_pdf(tmp_path):
    pdf = fitz.open()
    pdf.new_page().insert_text((60, 60), "A locked document with enough text on its page.")
    pdf.save(tmp_path / "l.pdf", encryption=fitz.PDF_ENCRYPT_AES_256, user_pw="123", owner_pw="456")
    for pw in (None, "bad"):
        with pytest.raises(DocumentError, match="password"):
            load_document(tmp_path / "l.pdf", password=pw)
    assert "locked document" in load_document(tmp_path / "l.pdf", password="123")[0]["text"]


@needs_ocr
def test_english_columns_read_left_first_and_single_arabic_word(tmp_path):
    img = Image.new("RGB", (1600, 700), "white")
    draw = ImageDraw.Draw(img)
    for i in range(8):
        draw.text((60, 60 + 60 * i), f"left column line number {i}", font=font(34), fill="black")
        draw.text((900, 60 + 60 * i), f"right side sentence number {i}", font=font(34), fill="black")
    img.save(tmp_path / "c.png")
    text = load_document(tmp_path / "c.png")[0]["text"]
    assert text.index("left column") < text.index("right side")
    one = Image.new("RGB", (600, 200), "white")
    ImageDraw.Draw(one).text((450, 80), "العربي", font=font(48), fill="black", anchor="ra", direction="rtl")
    one.save(tmp_path / "w.png")
    assert "العربي" in load_document(tmp_path / "w.png")[0]["text"]


def test_control_characters_become_spaces_and_odd_tables_stay_plain():
    from document_ai.ingest import _clean, _simple_table
    text = _clean("Founded\x0bby\x10Saaty")
    assert text == "Founded by Saaty" and len(text.splitlines()) == 1
    assert _simple_table([["Item", "Room"], ["Printer", "108"]])
    assert not _simple_table([["", "Scores", None], ["", "Salary", "Content"]])


def test_matrix_without_lines_keeps_rows_and_column_names(tmp_path):
    pdf = fitz.open()
    page = pdf.new_page()
    page.insert_text((60, 50), "Pairwise comparison of the selection criteria below")
    xs = [60, 180, 260, 340]
    for r, row in enumerate([["", "Price", "Speed", "Size"], ["Price", "1", "1/5", "1/3"],
                             ["Speed", "5", "1", "2"], ["Size", "3", "1/2", "1"]]):
        for x, v in zip(xs, row):
            if v:
                page.insert_text((x, 100 + 24 * r), v)
    pdf.save(tmp_path / "g.pdf")
    from document_ai.grid import find_grids
    with fitz.open(tmp_path / "g.pdf") as doc:
        words = [w[:5] for w in doc[0].get_text("words")]
    text = find_grids(words)[0][0]
    assert "Price: Price = 1, Speed = 1/5, Size = 1/3." in text
    assert "Size: Price = 3, Speed = 1/2, Size = 1." in text
    read = load_document(tmp_path / "g.pdf")[0]["text"]          # whichever path is taken
    assert "1/5" in read and read.count("1/5") == 1
