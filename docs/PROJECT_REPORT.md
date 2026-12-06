# CampusGuide: College Document Assistant — Project Report

## 1. Abstract
Students often need exact information from syllabi, circulars, notices and academic policies, but
searching many documents manually is slow, and general-purpose chatbots may give answers not grounded
in the institution's documents. CampusGuide is a document-based question-answering assistant. Users
upload academic documents and ask questions in natural language. The system retrieves the most relevant
passages and generates a concise, grounded answer, displaying the supporting document name and page
number so the user can verify it.

## 2. Problem Statement
- Manual search across several documents is time-consuming.
- Users struggle to locate the exact clause relevant to their question.
- Generic chatbots hallucinate and cannot cite institutional sources.

## 3. Objectives
| # | Objective | How it is met |
|---|-----------|---------------|
| 1 | Accept and process syllabi, circulars, notices, policies | `ingest.py` handles PDF, DOCX, TXT, MD |
| 2 | Natural-language questions and retrieval | `retriever.py` (TF-IDF + optional embeddings) |
| 3 | Context-grounded answers, fewer unsupported responses | Strict prompt + relevance threshold + "not found" fallback |
| 4 | Show source document and page number | Every chunk carries (source, page); shown in UI |
| 5 | Simple, user-friendly interface | Streamlit chat UI (`app.py`) |

## 4. Scope
In scope: text-based documents, English questions, single-institution use, prototype quality.
Out of scope: OCR of scanned documents, user authentication, multilingual support, persistent database.

## 5. Technology Stack
| Layer | Technology |
|-------|-----------|
| Language | Python 3.10+ |
| UI | Streamlit |
| Parsing | pypdf, python-docx |
| Retrieval | scikit-learn TF-IDF (unigram+bigram); optional sentence-transformers `all-MiniLM-L6-v2` |
| Generation | Anthropic Claude API (optional) / extractive fallback |
| Testing | pytest |

## 6. System Requirements
**Functional:** upload documents; build index; accept question; return answer; show source, page, excerpt; handle no-answer case; handle unsupported files.
**Non-functional:** answers in seconds for typical document sets; runs on a normal laptop with no GPU; works offline; modular code.

## 7. System Architecture
```
 ┌──────────┐   ┌───────────┐   ┌───────────┐   ┌─────────────┐
 │ Upload   │──▶│ Ingestion │──▶│ Chunking  │──▶│ Index       │
 │ documents│   │ page text │   │ (src,page)│   │ TF-IDF/emb. │
 └──────────┘   └───────────┘   └───────────┘   └──────┬──────┘
                                                       │ top-k chunks
 ┌──────────┐   ┌────────────────────────┐   ┌─────────▼───────┐
 │ Question │──▶│ Retriever (score ≥ min)│──▶│ Generator       │
 └──────────┘   └────────────────────────┘   │ Claude / extract│
                                             └─────────┬───────┘
                          Answer + source + page + excerpt ▼ UI
```

## 8. Module Design
1. **Ingestion** – PDF: one `PageText` per real page. DOCX/TXT: paragraphs grouped into ~3000-char virtual pages (`\f` = page break). Text is cleaned (null bytes, whitespace).
2. **Chunking** – 120-word windows with 30-word overlap; chunks never cross page boundaries, so every chunk maps to exactly one citation.
3. **Retrieval** – TF-IDF cosine similarity (stop-words removed, sublinear TF, 1–2-grams). If embeddings are enabled, score = 0.5·TF-IDF + 0.5·dense cosine (hybrid). Results below `min_score = 0.05` are dropped, which makes unrelated questions return nothing.
4. **Generation**
   - *Claude mode*: top-k excerpts, labelled with source and page, are sent with a system prompt that forbids outside knowledge and requires the exact "not found" sentence when the context lacks the answer.
   - *Extractive mode*: sentences are scored by term overlap with the question (stop-words removed, 5-character prefix stemming); only near-best sentences (max 2) are returned.
   - If the API call fails, the system falls back to extractive mode automatically.
5. **Pipeline** – `CampusGuide.add_documents()` (re-uploading a file replaces its old chunks) and `ask()`.
6. **UI** – sidebar: upload, options, indexed-document list; main: chat with expandable Sources panel (file, page, relevance, excerpt).

## 9. How Hallucination Is Reduced
- Answers use only retrieved excerpts (RAG), never the model's general knowledge.
- Relevance threshold: no relevant chunk → fixed "not found" message, no LLM call.
- Prompt instructs the model not to invent dates, numbers or rules.
- Mandatory citations let users verify each answer.

## 10. Testing
Eight automated tests (`tests/test_pipeline.py`) using the demo documents:

| Test | Checks | Result |
|------|--------|--------|
| Page numbers from form-feed | Virtual pagination | Pass |
| Chunk metadata and overlap | Chunks keep source/page | Pass |
| Attendance question | Answer "75 percent", cites attendance_policy.txt p.1 | Pass |
| Fee deadline question | Answer "25 November 2026", cites exam_circular.txt | Pass |
| Page-2 citation | Mobile-phone rule cited to page 2 | Pass |
| Out-of-scope question | Returns "not found", no sources | Pass |
| Unsupported file type | `.exe` rejected with error | Pass |
| No documents uploaded | Prompts user to upload | Pass |

All 8 passed in the development environment. Because that environment was offline without pytest,
they were run with a small stand-in runner; please run `pytest -q` on your machine to confirm. The
Streamlit interface, Claude API mode and embedding mode need to be tried on your machine (they require
packages/network not available during development).

Sample outputs (offline mode):
- *"What is the minimum attendance required for the exam?"* → "Every student must maintain a minimum attendance of 75 percent in each course..." (attendance_policy.txt, p.1)
- *"Are mobile phones allowed in the examination hall?"* → "Mobile phones and smart watches are strictly prohibited..." (exam_circular.txt, p.2)
- *"Who won the cricket world cup?"* → "I could not find this information in the uploaded documents."

## 11. Limitations
- Extractive mode can return a related extra sentence and cannot combine facts; Claude mode is better.
- TF-IDF matches words, not meaning (e.g. "fees" vs "charges"); enable embeddings to improve this.
- No OCR for scanned PDFs; tables in PDFs may extract poorly.
- Index is in memory and is lost when the session ends.
- Virtual pages for DOCX/TXT are approximate.

## 12. Future Enhancements
OCR (Tesseract) for scanned notices; persistent vector store (FAISS/Chroma); re-ranking; multilingual
questions; conversation memory for follow-up questions; admin-managed shared document library; login
and role-based access; feedback buttons and answer-quality evaluation set.

## 13. Conclusion
CampusGuide demonstrates a practical use of document retrieval and generative AI for an academic
setting. It gives students quick answers to policy and schedule questions, with page-level references
that build trust, and it is modular enough to extend into a full institutional assistant.

## 14. Expected Outcomes Mapping
| Expected outcome | Status |
|------------------|--------|
| Working prototype answering from uploaded documents | Delivered (`app.py` + `campusguide/`) |
| Faster access to syllabi/circulars/policies | Chat Q&A over multiple documents |
| Source- and page-level references | Shown for every answer |
| User-friendly document assistant | Streamlit chat interface |

## 15. References
- Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks", NeurIPS 2020.
- Salton & Buckley, "Term-weighting approaches in automatic text retrieval", 1988.
- Reimers & Gurevych, "Sentence-BERT", EMNLP 2019.
- Streamlit, scikit-learn, pypdf, python-docx and Anthropic API documentation.
