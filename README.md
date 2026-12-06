# 🎓 CampusGuide: College Document Assistant

A document-based question-answering assistant (Retrieval-Augmented Generation) that answers student
questions from uploaded syllabi, circulars, notices and academic policies, and shows the **source
document and page number** for every answer.

## Features
- Save PDF, DOCX, TXT, and MD documents to a shared, persistent library
- Ask questions in natural language through a chat interface
- Answers grounded only in your documents; out-of-scope questions get "I could not find this..."
- Source file, page number, relevance score and supporting excerpt shown for each answer
- Works fully offline (extractive mode); optional Claude-written answers with an API key
- Optional semantic retrieval with sentence-transformers

## Quick start
```bash
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
1. In the sidebar, upload college documents (try the files in `sample_docs/` for a demo) and save them to the library.
2. Ask a question, e.g. *"What is the minimum attendance required for exams?"* Saved documents are available in every session.
3. Open **Sources** under the answer to verify file, page and excerpt.

Optional: paste an Anthropic API key in the sidebar (or set `ANTHROPIC_API_KEY`) for fluent
LLM answers. Set `CLAUDE_MODEL` to change the model (default `claude-sonnet-5-5`).

The library is stored in `data/library.sqlite3` by default. Set `CAMPUSGUIDE_LIBRARY_PATH`
to use a different database file. Back up that file to retain the original documents and
searchable text when moving the project. Uploading the same filename replaces that document.

## Project structure
```
app.py                    Streamlit user interface
campusguide/ingest.py     Reads PDF/DOCX/TXT into page-level text
campusguide/library.py    Stores originals and searchable pages in SQLite
campusguide/chunker.py    Overlapping word chunks that keep (source, page)
campusguide/retriever.py  TF-IDF (+ optional embeddings) search
campusguide/generator.py  Grounded answer: Claude API or offline extractive
campusguide/pipeline.py   Orchestrates the whole flow
tests/test_pipeline.py    Unit / end-to-end tests
sample_docs/              Demo documents
docs/PROJECT_REPORT.md    Full project documentation
```

## Run the tests
```bash
pip install pytest && pytest -q
```

## Notes and limitations
- DOCX and TXT have no real pages, so ~3000-character "virtual pages" are used (a form-feed `\f` forces a page break). PDFs use true page numbers.
- CampusGuide runs local OCR on PDF pages without usable text. Low-quality scans may still be unreadable. The OCR engine may download its model files on first use.
- Offline extractive mode picks relevant sentences and cannot reason across them; use Claude mode for best answer quality.
