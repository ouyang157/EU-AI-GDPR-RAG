"""Unit tests for QdrantVectorStore against an in-memory Qdrant instance."""

import pytest

from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.vector_store import QdrantVectorStore, chunk_id_to_uuid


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


def test_chunk_id_to_uuid_is_deterministic_and_unique() -> None:
    assert chunk_id_to_uuid("eu_ai_act:art_5") == chunk_id_to_uuid("eu_ai_act:art_5")
    assert chunk_id_to_uuid("eu_ai_act:art_5") != chunk_id_to_uuid("gdpr:art_5")


def test_upsert_chunks_is_idempotent_and_validates_length() -> None:
    store = QdrantVectorStore(path=":memory:", vector_size=4)
    ai_chunk = _sample_chunk("eu_ai_act:art_5", RegulationId.EU_AI_ACT, 5, "Prohibited AI.")
    gdpr_chunk = _sample_chunk("gdpr:art_4", RegulationId.GDPR, 4, "Definitions.")

    with pytest.raises(ValueError, match="same length"):
        store.upsert_chunks([ai_chunk], [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]])

    inserted = store.upsert_chunks(
        [ai_chunk, gdpr_chunk],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
    )
    assert inserted == 2
    assert store.count() == 2

    updated_ai_chunk = _sample_chunk(
        "eu_ai_act:art_5", RegulationId.EU_AI_ACT, 5, "Prohibited AI updated."
    )
    store.upsert_chunks([updated_ai_chunk], [[1.0, 0.0, 0.0, 0.0]])
    assert store.count() == 2


def test_search_ranks_by_cosine_similarity() -> None:
    store = QdrantVectorStore(path=":memory:", vector_size=4)
    ai_chunk = _sample_chunk("eu_ai_act:art_5", RegulationId.EU_AI_ACT, 5, "Prohibited AI.")
    gdpr_chunk = _sample_chunk("gdpr:art_4", RegulationId.GDPR, 4, "Definitions.")
    store.upsert_chunks(
        [ai_chunk, gdpr_chunk],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
    )

    results = store.search([1.0, 0.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2
    assert results[0].chunk_id == "eu_ai_act:art_5"
    assert results[0].source == "dense"
    assert results[0].score == pytest.approx(1.0)


def test_search_filters_by_regulation() -> None:
    store = QdrantVectorStore(path=":memory:", vector_size=4)
    ai_chunk = _sample_chunk("eu_ai_act:art_5", RegulationId.EU_AI_ACT, 5, "Prohibited AI.")
    gdpr_chunk = _sample_chunk("gdpr:art_4", RegulationId.GDPR, 4, "Definitions.")
    store.upsert_chunks(
        [ai_chunk, gdpr_chunk],
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
    )

    results = store.search([1.0, 0.0, 0.0, 0.0], top_k=5, regulation=RegulationId.GDPR)

    assert len(results) == 1
    assert results[0].chunk.regulation == RegulationId.GDPR


def test_search_filters_by_article_number_and_combined_filters() -> None:
    store = QdrantVectorStore(path=":memory:", vector_size=4)
    ai_art5 = _sample_chunk("eu_ai_act:art_5", RegulationId.EU_AI_ACT, 5, "Prohibited AI.")
    ai_art6 = _sample_chunk("eu_ai_act:art_6", RegulationId.EU_AI_ACT, 6, "Classification rules.")
    gdpr_art5 = _sample_chunk("gdpr:art_5", RegulationId.GDPR, 5, "Principles.")
    store.upsert_chunks(
        [ai_art5, ai_art6, gdpr_art5],
        [[1.0, 0.0, 0.0, 0.0], [0.9, 0.1, 0.0, 0.0], [0.8, 0.2, 0.0, 0.0]],
    )

    art5_only = store.search([1.0, 0.0, 0.0, 0.0], top_k=5, article_number=5)
    assert {r.chunk_id for r in art5_only} == {"eu_ai_act:art_5", "gdpr:art_5"}

    gdpr_art5_only = store.search(
        [1.0, 0.0, 0.0, 0.0],
        top_k=5,
        regulation=RegulationId.GDPR,
        article_number=5,
    )
    assert len(gdpr_art5_only) == 1
    assert gdpr_art5_only[0].chunk_id == "gdpr:art_5"
