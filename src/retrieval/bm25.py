"""Lexical BM25 retriever over legal ArticleChunks."""

import re

from rank_bm25 import BM25Okapi

from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.vector_store import SearchResult

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize_legal_text(text: str) -> list[str]:
    """Lowercase and extract alphanumeric tokens for BM25 lexical matching."""
    # Keeping digits alongside words preserves legal identifiers like '2024', '1689',
    # and 'article 5' while stripping punctuation and typographical quotes.
    return _TOKEN_RE.findall(text.lower())


class BM25Retriever:
    """In-memory BM25Okapi lexical retriever with composable metadata filtering."""

    def __init__(self, chunks: list[ArticleChunk]) -> None:
        self._chunks = list(chunks)
        if self._chunks:
            tokenized_corpus = [tokenize_legal_text(c.text) for c in self._chunks]
            self._bm25: BM25Okapi | None = BM25Okapi(tokenized_corpus)
        else:
            self._bm25 = None

    def search(
        self,
        query: str,
        top_k: int = 5,
        regulation: RegulationId | None = None,
        article_number: int | None = None,
    ) -> list[SearchResult]:
        """Rank chunks by BM25 score with optional regulation and article filters."""
        query_tokens = tokenize_legal_text(query)
        if self._bm25 is None or not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        valid_chunks = []
        for i, chunk in enumerate(self._chunks):
            score = scores[i]
            if score <= 0.0:
                continue
            pass_regulation = regulation is None or chunk.regulation == regulation
            pass_article = article_number is None or chunk.article_number == article_number
            if pass_regulation and pass_article:
                valid_chunks.append(
                    SearchResult(
                        chunk_id=chunk.chunk_id, score=float(score), chunk=chunk, source="bm25"
                    )
                )
        valid_chunks = sorted(valid_chunks, key=lambda x: x.score, reverse=True)
        return valid_chunks[:top_k]
