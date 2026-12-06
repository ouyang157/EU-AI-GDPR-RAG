"""Unit tests for Reciprocal Rank Fusion and HybridRetriever."""

import numpy as np
import pytest

from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.embeddings import EmbeddingClient
from src.retrieval.hybrid import HybridRetriever, reciprocal_rank_fusion
from src.retrieval.vector_store import QdrantVectorStore, SearchResult


def _sample_chunk(
    chunk_id: str,
    regulation: RegulationId,
    article_number: int,
    text: str,
) -> ArticleChunk:
    celex_id = "32024R1689" if regulation == RegulationId.EU_AI_ACT else "32016R0679"
    return ArticleChunk(
        chunk_id=chunk_id,
        regulation=regulation,
        celex_id=celex_id,
        article_number=article_number,
        article_title=f"Article {article_number}",
        text=text,
    )


def _sample_result(
    chunk_id: str,
    score: float,
    source: str,
    regulation: RegulationId = RegulationId.EU_AI_ACT,
    article_number: int = 5,
) -> SearchResult:
    chunk = _sample_chunk(chunk_id, regulation, article_number, f"Text for {chunk_id}")
    return SearchResult(chunk_id=chunk_id, score=score, chunk=chunk, source=source)  # type: ignore[arg-type]


class _FakeEmbedModel:
    """Deterministic 4-dim embedder for fast offline HybridRetriever tests."""

    def embed(self, texts: list[str]):
        for _ in texts:
            yield np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def test_rrf_boosts_consensus_chunk_appearing_in_both_lists() -> None:
    dense = [
        _sample_result("eu_ai_act:art_5", 0.9, "dense"),
        _sample_result("eu_ai_act:art_6", 0.8, "dense", article_number=6),
    ]
    bm25 = [
        _sample_result("gdpr:art_4", 15.0, "bm25", regulation=RegulationId.GDPR, article_number=4),
        _sample_result("eu_ai_act:art_5", 10.0, "bm25"),
    ]

    fused = reciprocal_rank_fusion([dense, bm25], k=60, top_k=5)

    assert fused[0].chunk_id == "eu_ai_act:art_5"
    assert fused[0].source == "hybrid"
    assert fused[0].score == pytest.approx(1.0 / 61 + 1.0 / 62)


def test_rrf_respects_top_k_and_handles_empty_lists() -> None:
    assert reciprocal_rank_fusion([], top_k=5) == []
    assert reciprocal_rank_fusion([[], []], top_k=5) == []

    dense = [_sample_result("eu_ai_act:art_5", 0.9, "dense")]
    bm25 = [
        _sample_result("gdpr:art_4", 15.0, "bm25", regulation=RegulationId.GDPR, article_number=4)
    ]
    assert len(reciprocal_rank_fusion([dense, bm25], top_k=1)) == 1


def _build_hybrid_fixture() -> HybridRetriever:
    chunks = [
        _sample_chunk(
            "eu_ai_act:art_5",
            RegulationId.EU_AI_ACT,
            5,
            "Prohibited AI practices including social scoring.",
        ),
        _sample_chunk(
            "eu_ai_act:art_6",
            RegulationId.EU_AI_ACT,
            6,
            "Classification rules for high-risk AI systems.",
        ),
        _sample_chunk(
            "gdpr:art_5",
            RegulationId.GDPR,
            5,
            "Principles relating to processing of personal data and social safeguards.",
        ),
        _sample_chunk(
            "gdpr:art_17",
            RegulationId.GDPR,
            17,
            "Right to erasure and right to be forgotten.",
        ),
    ]
    vectors = [
        [1.0, 0.0, 0.0, 0.0],
        [0.8, 0.2, 0.0, 0.0],
        [0.9, 0.1, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
    ]
    store = QdrantVectorStore(path=":memory:", vector_size=4)
    store.upsert_chunks(chunks, vectors)
    bm25 = BM25Retriever(chunks)
    embedder = EmbeddingClient(model=_FakeEmbedModel())
    return HybridRetriever(embedder=embedder, vector_store=store, bm25=bm25)


def test_hybrid_retriever_supports_dense_and_bm25_modes() -> None:
    retriever = _build_hybrid_fixture()

    dense_only = retriever.search("social scoring", top_k=2, mode="dense")
    assert len(dense_only) == 2
    assert all(r.source == "dense" for r in dense_only)

    bm25_only = retriever.search("social scoring", top_k=2, mode="bm25")
    assert len(bm25_only) == 1
    assert bm25_only[0].source == "bm25"
    assert bm25_only[0].chunk_id == "eu_ai_act:art_5"


def test_hybrid_retriever_fuses_dense_and_bm25_with_filters() -> None:
    retriever = _build_hybrid_fixture()

    fused = retriever.search("social scoring", top_k=3, mode="hybrid")
    assert fused[0].chunk_id == "eu_ai_act:art_5"
    assert all(r.source == "hybrid" for r in fused)

    gdpr_filtered = retriever.search(
        "social",
        top_k=3,
        mode="hybrid",
        regulation=RegulationId.GDPR,
    )
    assert gdpr_filtered
    assert all(r.chunk.regulation == RegulationId.GDPR for r in gdpr_filtered)
