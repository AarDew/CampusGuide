"""Document ingestion: turns PDF / DOCX / TXT / MD files into page-level text."""
from __future__ import annotations
import io
import re
from contextlib import closing
from dataclasses import dataclass
from threading import Lock

SUPPORTED = ("pdf", "docx", "txt", "md")
VIRTUAL_PAGE_CHARS = 3000  # DOCX/TXT have no real pages; we create virtual ones.
_OCR_LOCK = Lock()  # PDFium calls must be serialized across Streamlit sessions.


@dataclass
class PageText:
    source: str
    page: int
    text: str


def _clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _virtual_pages(source: str, text: str) -> list[PageText]:
    """Split flat text into ~3000-char pages on paragraph boundaries.
    A form-feed character (\\f) is honoured as an explicit page break."""
    pages: list[PageText] = []
    n = 1
    for block in text.split("\f"):
        block = _clean(block)
        buf = ""
        for para in re.split(r"\n\s*\n", block):
            if buf and len(buf) + len(para) > VIRTUAL_PAGE_CHARS:
                pages.append(PageText(source, n, _clean(buf)))
                n += 1
                buf = ""
            buf += para + "\n\n"
        if buf.strip():
            pages.append(PageText(source, n, _clean(buf)))
        n += 1
    return pages


def _recognize_pdf_pages(data: bytes, indexes: list[int]) -> dict[int, str]:
    from pypdfium2 import PdfDocument
    from rapidocr import RapidOCR

    texts = {}
    with _OCR_LOCK, closing(PdfDocument(data)) as document:
        recognize = RapidOCR()
        for index in indexes:
            with closing(document[index]) as page:
                scale = min(2.5, 2800 / max(page.get_size()))
                with closing(page.render(scale=scale)) as bitmap:
                    result = recognize(bitmap.to_pil())
                    texts[index] = "\n".join(result.txts or ())
    return texts


def _pdf_pages(name: str, data: bytes) -> list[PageText]:
    from pypdf import PdfReader
    from pypdf.errors import PdfReadError

    reader = PdfReader(io.BytesIO(data))
    try:
        texts = [page.extract_text() or "" for page in reader.pages]
    except PdfReadError as error:
        if not str(error).startswith("More than one /FontFile found"):
            raise

        # Some PDFs include competing embedded fonts. Try a second extractor
        # while keeping the original file and its page numbering intact.
        from pdfminer.high_level import extract_pages
        from pdfminer.layout import LTTextContainer

        texts = [
            "\n".join(element.get_text() for element in page if isinstance(element, LTTextContainer))
            for page in extract_pages(io.BytesIO(data))
        ]

    texts = [_clean(text) for text in texts]
    texts.extend([""] * (len(reader.pages) - len(texts)))
    needs_ocr = [
        index for index, page in enumerate(reader.pages)
        if "/Contents" in page and not any(char.isalnum() for char in texts[index])
    ]
    if needs_ocr:
        for index, text in _recognize_pdf_pages(data, needs_ocr).items():
            texts[index] = _clean(text)
    if not any(char.isalnum() for text in texts for char in text):
        raise ValueError("No searchable text could be read. Try a clearer scan or a text-based PDF.")

    return [
        PageText(name, number, text)
        for number, text in enumerate(texts, start=1)
        if text
    ]


def load_document(name: str, data: bytes) -> list[PageText]:
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext not in SUPPORTED:
        raise ValueError(f"Unsupported file type '.{ext}'. Supported: {', '.join(SUPPORTED)}")

    if ext == "pdf":
        return _pdf_pages(name, data)

    if ext == "docx":
        from docx import Document
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        return _virtual_pages(name, "\n\n".join(parts))

    return _virtual_pages(name, data.decode("utf-8", errors="ignore"))
