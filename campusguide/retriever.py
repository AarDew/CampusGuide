"""Hybrid retriever: TF-IDF (always) + optional sentence-embeddings."""
from __future__ import annotations
import re
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from .chunker import Chunk
from .matching import course_list_kinds, normalize, terms, trigrams


class Retriever:
    def __init__(self, chunks: list[Chunk], use_embeddings: bool = False,
                 embed_model: str = "all-MiniLM-L6-v2"):
        if not chunks:
            raise ValueError("No chunks to index.")
        self.chunks = chunks
        texts = [c.text for c in chunks]
        self.chunk_terms = [set(terms(text)) for text in texts]
        self.chunk_phrases = [trigrams(text) for text in texts]
        self.tfidf = TfidfVectorizer(ngram_range=(1, 2), stop_words="english", sublinear_tf=True)
        analyze = self.tfidf.build_analyzer()
        if not any(analyze(text) for text in texts):
            self.tfidf.set_params(stop_words=None, token_pattern=r"(?u)\b\w+\b")
        self.tfidf_matrix = self.tfidf.fit_transform([normalize(text) for text in texts])
        self.embedder = None
        self.emb_matrix = None
        if use_embeddings:
            try:
                from sentence_transformers import SentenceTransformer
                self.embedder = SentenceTransformer(embed_model)
                self.emb_matrix = self.embedder.encode(texts, normalize_embeddings=True)
            except Exception:  # library/model unavailable -> TF-IDF only
                self.embedder = None

    @property
    def backend(self) -> str:
        return "TF-IDF + embeddings" if self.embedder is not None else "TF-IDF"

    def search(self, query: str, k: int = 4, min_score: float = 0.05):
        """Return up to k (Chunk, score) pairs, best first, above min_score."""
        if not query.strip() or k <= 0:
            return []
        scores = cosine_similarity(self.tfidf.transform([normalize(query)]), self.tfidf_matrix).ravel()
        if self.embedder is not None:
            q = self.embedder.encode([query], normalize_embeddings=True)
            dense = (self.emb_matrix @ q.T).ravel()
            scores = 0.5 * scores + 0.5 * np.clip(dense, 0, None)
        query_terms = set(terms(query))
        if query_terms:
            weights = {
                term: self.tfidf.idf_[self.tfidf.vocabulary_[term]]
                if term in self.tfidf.vocabulary_ else 1.0
                for term in query_terms
            }
            total = sum(weights.values())
            coverage = np.array([
                sum(weights[term] for term in query_terms & words) / total
                for words in self.chunk_terms
            ])
            scores += 0.22 * coverage
            metrics = query_terms & {"sgpa", "cgpa"}
            if metrics and "calculate" in query_terms:
                for index, chunk in enumerate(self.chunks):
                    if any(re.search(rf"(?m)^\s*{metric.upper()}\s*=\s*$", chunk.text) for metric in metrics):
                        scores[index] += 0.20
        phrases = trigrams(query)
        if phrases:
            scores += np.array([min(.24, .08 * len(phrases & indexed)) for indexed in self.chunk_phrases])
        kinds = course_list_kinds(query)
        if kinds:
            semesters = {term for term in query_terms if term.startswith("semester") and term[8:].isdigit()}
            for index, chunk in enumerate(self.chunks):
                if chunk.kind in kinds and (not semesters or chunk.label in semesters):
                    scores[index] += 0.5
        order = np.argsort(scores)[::-1][:k]
        return [(self.chunks[i], float(scores[i])) for i in order if scores[i] >= min_score]
