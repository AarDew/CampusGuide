import pathlib
import sqlite3
from contextlib import closing
from io import BytesIO
from types import SimpleNamespace
import pytest
from campusguide.pipeline import CampusGuide
from campusguide.chunker import chunk_pages
from campusguide.ingest import PageText, load_document
from campusguide.generator import NOT_FOUND
from campusguide.retriever import Retriever

DOCS = pathlib.Path(__file__).parent.parent / "sample_docs"


def _guide():
    g = CampusGuide()
    g.add_documents([(p.name, p.read_bytes()) for p in DOCS.glob("*.txt")])
    return g


def test_page_numbers_from_formfeed():
    pages = load_document("a.txt", b"first page\n\fsecond page")
    assert [p.page for p in pages] == [1, 2]


def test_chunks_keep_metadata_and_overlap():
    chunks = chunk_pages([PageText("d.txt", 3, " ".join(f"w{i}" for i in range(300)))], 100, 20)
    assert len(chunks) >= 3 and all(c.page == 3 and c.source == "d.txt" for c in chunks)


def test_attendance_answer_and_source():
    ans = _guide().ask("What is the minimum attendance required for the exam?")
    assert "75 percent" in ans.text
    assert ans.sources[0][0].source == "attendance_policy.txt" and ans.sources[0][0].page == 1


def test_fee_deadline_from_circular():
    ans = _guide().ask("What is the last date to pay the examination fee?")
    assert "25 November 2026" in ans.text and ans.sources[0][0].source == "exam_circular.txt"


def test_page_two_citation():
    ans = _guide().ask("Are mobile phones allowed in the examination hall?")
    assert ans.sources[0][0].page == 2


def test_out_of_scope_question_not_hallucinated():
    ans = _guide().ask("Who won the cricket world cup?")
    assert ans.text == NOT_FOUND and ans.sources == []


def test_unsupported_file_type():
    with pytest.raises(ValueError):
        load_document("x.exe", b"")


def test_no_documents_uploaded():
    assert "upload" in CampusGuide().ask("hello").text.lower()


def test_formfeed_preserves_blank_page_numbers():
    pages = load_document("a.txt", b"first page\f\fthird page")
    assert [page.page for page in pages] == [1, 3]


def test_failed_upload_preserves_existing_document_and_index():
    guide = _guide()
    documents = guide.documents.copy()
    retriever = guide.retriever
    with pytest.raises(ValueError, match="empty.txt"):
        guide.add_documents([("attendance_policy.txt", b"Replacement policy"), ("empty.txt", b" ")])
    assert guide.documents == documents
    assert guide.retriever is retriever
    assert "75 percent" in guide.ask("What is the minimum attendance required?").text


def test_short_extractive_answer_cites_its_source():
    guide = CampusGuide()
    guide.add_documents([("notice.txt", b"Exam room: B12\nBring your ID.")])
    answer = guide.ask("What is the exam room?")
    assert answer.text == "Exam room: B12"
    assert [(chunk.source, chunk.page) for chunk, _ in answer.sources] == [("notice.txt", 1)]


def test_index_accepts_a_document_with_only_single_character_terms():
    guide = CampusGuide()
    guide.add_documents([("rooms.txt", b"A B C")])
    assert guide.retriever.search("B")[0][0].source == "rooms.txt"


def test_persistent_library_loads_documents_in_a_fresh_guide(tmp_path):
    path = tmp_path / "data" / "library.sqlite3"
    filename = "attendance_policy.txt"
    original = (DOCS / filename).read_bytes()
    CampusGuide(library_path=path).add_documents([(filename, original)])

    fresh_guide = CampusGuide(library_path=path)
    answer = fresh_guide.ask("What is the minimum attendance required?")
    assert "75 percent" in answer.text
    assert [(chunk.source, chunk.page) for chunk, _ in answer.sources] == [(filename, 1)]
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT original FROM documents WHERE name = ?", (filename,)).fetchone() == (original,)


def test_shared_library_refreshes_and_rejects_failed_batches(tmp_path):
    path = tmp_path / "library.sqlite3"
    first = CampusGuide(library_path=path)
    second = CampusGuide(library_path=path)
    first.add_documents([("notice.txt", b"Exam room: B12")])
    assert "B12" in second.ask("What is the exam room?").text
    second.add_documents([("notice.txt", b"Exam room: C14")])
    assert "C14" in first.ask("What is the exam room?").text

    with pytest.raises(ValueError, match="empty.txt"):
        first.add_documents([("notice.txt", b"Exam room: A10"), ("empty.txt", b" ")])
    assert "C14" in CampusGuide(library_path=path).ask("What is the exam room?").text


def test_saves_pdf_with_duplicate_embedded_font_entries(tmp_path):
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    def pdf_dict(**values):
        return DictionaryObject({NameObject(f"/{key}"): value for key, value in values.items()})

    writer = PdfWriter()
    writer.add_blank_page(width=300, height=300)
    page = writer.add_blank_page(width=300, height=300)
    descriptor = pdf_dict(
        FontFile2=writer._add_object(DecodedStreamObject()),
        FontFile3=writer._add_object(DecodedStreamObject()),
    )
    font = pdf_dict(
        Type=NameObject("/Font"), Subtype=NameObject("/TrueType"),
        BaseFont=NameObject("/Helvetica"), Encoding=NameObject("/WinAnsiEncoding"),
        FontDescriptor=descriptor,
    )
    page[NameObject("/Resources")] = pdf_dict(Font=pdf_dict(F1=font))
    content = DecodedStreamObject()
    content.set_data(b"BT /F1 12 Tf 30 250 Td (Exam room: B12) Tj ET")
    page.replace_contents(content)
    data = BytesIO()
    writer.write(data)

    path = tmp_path / "library.sqlite3"
    CampusGuide(library_path=path).add_documents([("syllabus.pdf", data.getvalue())])
    answer = CampusGuide(library_path=path).ask("What is the exam room?")
    assert "B12" in answer.text
    assert [(chunk.source, chunk.page) for chunk, _ in answer.sources] == [("syllabus.pdf", 2)]


def _scanned_pdf():
    from PIL import Image, ImageDraw, ImageFont

    cover = Image.new("RGB", (850, 1100), "white")
    scan = cover.copy()
    ImageDraw.Draw(scan).text((60, 100), "Exam room: B12", fill="black", font=ImageFont.load_default(size=48))
    output = BytesIO()
    cover.save(output, format="PDF", save_all=True, append_images=[scan])
    return output.getvalue()


def test_saves_scanned_pdf_with_page_citation(tmp_path, monkeypatch):
    import rapidocr

    def recognize(image):
        # The second page has dark text. The first page is blank.
        lines = () if image.convert("L").getextrema() == (255, 255) else ("Exam room: B12",)
        return SimpleNamespace(txts=lines)

    monkeypatch.setattr(rapidocr, "RapidOCR", lambda: recognize)
    path = tmp_path / "library.sqlite3"
    CampusGuide(library_path=path).add_documents([("rules.pdf", _scanned_pdf())])
    answer = CampusGuide(library_path=path).ask("What is the exam room?")
    assert "B12" in answer.text
    assert [(chunk.source, chunk.page) for chunk, _ in answer.sources] == [("rules.pdf", 2)]


def test_course_list_and_registration_cite_different_pages():
    from campusguide.generator import answer_question

    syllabus = """B.E. in Artificial Intelligence & Data Science
VII Semester
Course Title
Paper setting Dept.
IPCC
S7ADI01 Natural Language Processing
S7AD01 Generative AI & Prompt Engineering
Open Elective Course-II
Total
"""
    rules = """7.3 Registration for Odd Semester
ii. A student has to register for all the courses offered in the semester. Partial registration of
courses is not permitted."""
    retriever = Retriever(chunk_pages([
        PageText("syllabus.pdf", 1, syllabus),
        PageText("rules.pdf", 26, rules),
        PageText("syllabus.pdf", 3, syllabus.replace("VII Semester", "VIII Semester")),
    ]))

    def ask(question):
        return answer_question(question, retriever.search(question))

    answer = ask("What courses are offered in Semester 7?")
    assert answer.text.count("\n- ") == 3
    assert "S7AD01 Generative AI" in answer.text
    assert [(chunk.source, chunk.page) for chunk, _ in answer.sources] == [("syllabus.pdf", 1)]

    answer = ask("Do I have to register for all courses offered in the semester?")
    assert answer.text.startswith("Yes.")
    assert "Partial registration of courses is not permitted." in answer.text
    assert [(chunk.source, chunk.page) for chunk, _ in answer.sources] == [("rules.pdf", 26)]

    answer = ask("What courses are offered?")
    assert "Which semester" in answer.text and not answer.sources
    answer = ask("What courses are offered in Semester 6?")
    assert answer.text == NOT_FOUND and not answer.sources


def test_numeric_question_requires_the_requested_quantity():
    from campusguide.generator import answer_question

    chunks = chunk_pages([
        PageText("regulations.pdf", 72, "The maximum number of courses per semester for a minor is 2."),
        PageText("regulations.pdf", 25, "Maximum credits for registration: students can register for up to "
                 "28 credits. These 28 credits include regular courses and backlogs."),
    ])
    question = "What is the maximum number of credits I can register for, including backlogs?"
    answer = answer_question(question, Retriever(chunks).search(question))
    assert "28 credits" in answer.text and "backlogs" in answer.text
    assert [(chunk.source, chunk.page) for chunk, _ in answer.sources] == [("regulations.pdf", 25)]
