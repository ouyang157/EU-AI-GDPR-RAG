"""Unit tests for legal tokenization and BM25 lexical retrieval."""

from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.bm25 import BM25Retriever, tokenize_legal_text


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


def test_tokenize_legal_text_lowercases_and_preserves_numbers() -> None:
    tokens = tokenize_legal_text("Article 5(1): ‘AI system’ 2024/1689")
    assert tokens == ["article", "5", "1", "ai", "system", "2024", "1689"]


def test_bm25_search_returns_empty_for_blank_query_or_empty_corpus() -> None:
    empty_retriever = BM25Retriever([])
    assert empty_retriever.search("prohibited") == []

    chunk = _sample_chunk("eu_ai_act:art_5", RegulationId.EU_AI_ACT, 5, "Prohibited AI practices.")
    retriever = BM25Retriever([chunk])
    assert retriever.search("   !!!   ") == []


def test_bm25_search_ranks_exact_legal_terms_first() -> None:
    chunks = [
        _sample_chunk(
            "eu_ai_act:art_5",
            RegulationId.EU_AI_ACT,
            5,
            "Prohibited AI practices including social scoring of natural persons.",
        ),
        _sample_chunk(
            "eu_ai_act:art_3",
            RegulationId.EU_AI_ACT,
            3,
            "Definitions: AI system means a machine-based system.",
        ),
        _sample_chunk(
            "gdpr:art_17",
            RegulationId.GDPR,
            17,
            "Right to erasure and right to be forgotten.",
        ),
        _sample_chunk(
            "gdpr:art_32",
            RegulationId.GDPR,
            32,
            "Security of processing and encryption measures.",
        ),
    ]
    retriever = BM25Retriever(chunks)

    results = retriever.search("social scoring", top_k=3)

    assert len(results) == 1
    assert results[0].chunk_id == "eu_ai_act:art_5"
    assert results[0].source == "bm25"
    assert results[0].score > 0.0


def test_bm25_search_filters_by_regulation_and_article_number() -> None:
    chunks = [
        _sample_chunk(
            "eu_ai_act:art_5",
            RegulationId.EU_AI_ACT,
            5,
            "Biometric processing and prohibited practices.",
        ),
        _sample_chunk(
            "gdpr:art_5",
            RegulationId.GDPR,
            5,
            "Principles relating to processing of personal data.",
        ),
        _sample_chunk(
            "gdpr:art_6",
            RegulationId.GDPR,
            6,
            "Lawfulness of processing personal data.",
        ),
        _sample_chunk(
            "eu_ai_act:art_99",
            RegulationId.EU_AI_ACT,
            99,
            "Penalties and administrative fines.",
        ),
    ]
    retriever = BM25Retriever(chunks)

    gdpr_only = retriever.search("processing", top_k=5, regulation=RegulationId.GDPR)
    assert len(gdpr_only) == 2
    assert {r.chunk.regulation for r in gdpr_only} == {RegulationId.GDPR}

    ai_art5_only = retriever.search(
        "processing",
        top_k=5,
        regulation=RegulationId.EU_AI_ACT,
        article_number=5,
    )
    assert len(ai_art5_only) == 1
    assert ai_art5_only[0].chunk_id == "eu_ai_act:art_5"
