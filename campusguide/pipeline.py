"""Glue: documents -> chunks -> index -> grounded answer."""
from __future__ import annotations
from pathlib import Path
from .ingest import load_document
from .chunker import chunk_pages
from .retriever import Retriever
from .generator import answer_question, Answer
from .library import DocumentLibrary


class CampusGuide:
    def __init__(self, use_embeddings: bool = False, api_key: str | None = None,
                 library_path: Path | None = None):
        self.use_embeddings = use_embeddings
        self.api_key = api_key
        self.chunks = []
        self.retriever: Retriever | None = None
        self.documents: dict[str, int] = {}  # filename -> number of pages
        self.library = DocumentLibrary(library_path) if library_path is not None else None
        self._revision = 0
        self._indexed_with_embeddings = use_embeddings
        self.refresh_library()

    def refresh_library(self) -> None:
        snapshot = self.library.read_if_changed(self._revision) if self.library else None
        if snapshot is not None:
            revision, pages_by_name = snapshot
            chunks = [chunk for pages in pages_by_name.values() for chunk in chunk_pages(pages)]
            self.retriever = Retriever(chunks, self.use_embeddings) if chunks else None
            self.documents = {name: len(pages) for name, pages in pages_by_name.items()}
            self.chunks = chunks
            self._revision = revision
        elif self.use_embeddings != self._indexed_with_embeddings:
            self.retriever = Retriever(self.chunks, self.use_embeddings) if self.chunks else None
        self._indexed_with_embeddings = self.use_embeddings

    def add_documents(self, files: list[tuple[str, bytes]]) -> dict[str, int]:
        if not files:
            return self.documents
        uploads = []
        for name, data in files:
            try:
                pages = load_document(name, data)
            except Exception as error:
                raise ValueError(f"{name}: {error}") from error
            if not any(char.isalnum() for page in pages for char in page.text):
                raise ValueError(f"{name}: No searchable text found.")
            uploads.append((name, data, pages))
        if self.library:
            self.library.save(uploads)
            self.refresh_library()
            return self.documents
        documents = self.documents.copy()
        chunks = self.chunks.copy()
        for name, _, pages in uploads:
            documents[name] = len(pages)
            chunks = [chunk for chunk in chunks if chunk.source != name]
            chunks.extend(chunk_pages(pages))
        retriever = Retriever(chunks, self.use_embeddings)
        self.documents, self.chunks, self.retriever = documents, chunks, retriever
        self._indexed_with_embeddings = self.use_embeddings
        return self.documents

    def ask(self, question: str, k: int = 8) -> Answer:
        self.refresh_library()
        if not self.retriever:
            return Answer("Please upload at least one document first.", [], "none")
        hits = self.retriever.search(question, k=k)
        return answer_question(question, hits, self.api_key)
