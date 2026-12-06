"""Splits page text into overlapping chunks while keeping source + page metadata."""
from __future__ import annotations
import re
from dataclasses import dataclass
from .ingest import PageText
from .matching import normalize


@dataclass
class Chunk:
    source: str
    page: int
    text: str
    label: str = ""
    rows: tuple[str, ...] = ()
    kind: str = ""
    program: str = ""


def _course_tables(page: PageText) -> list[Chunk]:
    heading = re.search(r"(?im)^\s*(?:[ivx]+\s+semester|semester\s+[ivx]+)\s*$", page.text)
    table = re.search(r"(?ims)^\s*Course Title\s+.*?\bDept\.\s*(.*?)^\s*Total\s*$", page.text)
    if not heading or not table or heading.end() > table.start():
        return []
    rows = tuple(
        line for raw in table[1].splitlines()
        if (line := raw.strip()) and re.search(r"[A-Za-z]{3}", line)
        and line not in {"IPCC", "PCC", "PEC", "OEC", "PROJ", "INT"}
    )
    if len(rows) < 2:
        return []
    title = heading[0].strip()
    program_line = re.search(r"(?im)^\s*((?:B\.E\.|B\.Tech\.|M\.Tech\.|MBA|MCA)\s+[^\n]+)",
                             page.text[:heading.start()])
    program = program_line[1].strip() if program_line else ""
    context = f"{program}\n" if program else ""
    label = normalize(title).strip()
    tables = [Chunk(page.source, page.page, context + f"{title} — Course Title\n" + "\n".join(rows),
                    label=label, rows=rows, kind="courses", program=program)]
    electives = re.compile(r"(?im)^\s*(Professional|Open) Elective(?: Course)?\s*\([^\n]+\)\s*$")
    descriptions = list(electives.finditer(page.text, table.end()))
    for index, entry in enumerate(descriptions):
        end = descriptions[index + 1].start() if index + 1 < len(descriptions) else len(page.text)
        body = re.split(r"(?m)^\s*1\)", page.text[entry.end():end], maxsplit=1)[0]
        rows = []
        code = ""
        for line in re.split(r"\n\s*\n", body):
            line = " ".join(line.split())
            if not line or line.lower().startswith("note:"):
                continue
            if re.fullmatch(r"[A-Z]{1,3}\d[A-Z\d]+", line):
                code = line
                continue
            rows.append(f"{code} {line}".strip())
            code = ""
        if rows:
            tables.append(Chunk(page.source, page.page, context + f"{title} — {entry[0].strip()}\n"
                                + "\n".join(rows), label=label, rows=tuple(rows), kind=entry[1].lower(),
                                program=program))
    return tables


def chunk_pages(pages: list[PageText], size: int = 120, overlap: int = 30) -> list[Chunk]:
    """Word-window chunking. Chunks never cross page boundaries, so every
    chunk maps to exactly one (document, page) citation."""
    if not 0 <= overlap < size:
        raise ValueError("overlap must be nonnegative and smaller than size")
    chunks: list[Chunk] = []
    step = size - overlap
    for p in pages:
        chunks.extend(_course_tables(p))
        words = list(re.finditer(r"\S+", p.text))
        if not words:
            continue
        for start in range(0, len(words), step):
            end = min(start + size, len(words))
            chunks.append(Chunk(p.source, p.page, p.text[words[start].start():words[end - 1].end()]))
            if end == len(words):
                break
    return chunks
