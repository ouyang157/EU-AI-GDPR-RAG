"""Hybrid retrieval combining Qdrant dense search and BM25 via Reciprocal Rank Fusion."""

from typing import Literal

from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.embeddings import EmbeddingClient
from src.retrieval.vector_store import QdrantVectorStore, SearchResult

RetrievalMode = Literal["hybrid", "dense", "bm25"]
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    result_lists: list[list[SearchResult]],
    k: int = DEFAULT_RRF_K,
    top_k: int = 5,
) -> list[SearchResult]:
    """Fuse multiple ranked result lists using Reciprocal Rank Fusion (RRF)."""
    scores: dict[str, float] = {}
    chunks_by_id: dict[str, ArticleChunk] = {}
    for results in result_lists:
        for rank, item in enumerate(results, start=1):
            scores[item.chunk_id] = scores.get(item.chunk_id, 0.0) + 1.0 / (k + rank)
            chunks_by_id[item.chunk_id] = item.chunk

    fused = [
        SearchResult(
            chunk_id=chunk_id,
            score=score,
            chunk=chunks_by_id[chunk_id],
            source="hybrid",
        )
        for chunk_id, score in scores.items()
    ]
    fused.sort(key=lambda r: r.score, reverse=True)
    return fused[:top_k]


class HybridRetriever:
    """Orchestrates dense, BM25, and RRF-fused hybrid retrieval with ablation support."""

    def __init__(
        self,
        embedder: EmbeddingClient,
        vector_store: QdrantVectorStore,
        bm25: BM25Retriever,
        rrf_k: int = DEFAULT_RRF_K,
        candidate_multiplier: int = 3,
    ) -> None:
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25 = bm25
        self.rrf_k = rrf_k
        self.candidate_multiplier = candidate_multiplier

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        regulation: RegulationId | None = None,
        article_number: int | None = None,
    ) -> list[SearchResult]:
        """Run retrieval in 'hybrid', 'dense', or 'bm25' mode with optional filters."""
        if mode == "bm25":
            return self.bm25.search(
                query,
                top_k=top_k,
                regulation=regulation,
                article_number=article_number,
            )

        if mode == "dense":
            query_vector = self.embedder.embed_query(query)
            return self.vector_store.search(
                query_vector,
                top_k=top_k,
                regulation=regulation,
                article_number=article_number,
            )

        if mode == "hybrid":
            # Over-fetch candidates per retriever so RRF has enough overlap before cutting to top_k.
            candidate_k = top_k * self.candidate_multiplier
            query_vector = self.embedder.embed_query(query)
            dense_results = self.vector_store.search(
                query_vector,
                top_k=candidate_k,
                regulation=regulation,
                article_number=article_number,
            )
            bm25_results = self.bm25.search(
                query,
                top_k=candidate_k,
                regulation=regulation,
                article_number=article_number,
            )
            return reciprocal_rank_fusion(
                [dense_results, bm25_results],
                k=self.rrf_k,
                top_k=top_k,
            )

        raise ValueError(f"Unsupported retrieval mode: {mode}")
