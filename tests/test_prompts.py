"""Offline unit tests for defensive prompt formatting and citation validation."""

import pytest

from src.generation.prompts import Citation, CitedAnswer, build_user_prompt, validate_citations
from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.vector_store import SearchResult


def _sample_result(chunk_id: str, article_number: int, text: str) -> SearchResult:
    chunk = ArticleChunk(
        chunk_id=chunk_id,
        regulation=RegulationId.EU_AI_ACT,
        celex_id="32024R1689",
        article_number=article_number,
        article_title=f"Article {article_number}",
        text=text,
    )
    return SearchResult(chunk_id=chunk_id, score=0.03, chunk=chunk, source="hybrid")


def test_build_user_prompt_includes_chunk_ids_and_question() -> None:
    results = [
        _sample_result("eu_ai_act:art_5:p_1", 5, "Social scoring shall be prohibited."),
        _sample_result("eu_ai_act:art_99", 99, "Administrative fines apply."),
    ]

    prompt = build_user_prompt("Is social scoring banned?", results)

    assert "<context>" in prompt
    assert '<excerpt chunk_id="eu_ai_act:art_5:p_1">' in prompt
    assert "Social scoring shall be prohibited." in prompt
    assert '<excerpt chunk_id="eu_ai_act:art_99">' in prompt
    assert "<question>\nIs social scoring banned?\n</question>" in prompt


def test_build_user_prompt_rejects_blank_query_and_handles_empty_results() -> None:
    with pytest.raises(ValueError, match="Query must not be empty"):
        build_user_prompt("   \n\t ", [])

    empty_prompt = build_user_prompt("What is GPAI?", [])
    assert "NO RELEVANT EXCERPTS RETRIEVED." in empty_prompt
    assert "<question>\nWhat is GPAI?\n</question>" in empty_prompt


def test_validate_citations_returns_empty_when_all_citations_are_grounded() -> None:
    results = [
        _sample_result("eu_ai_act:art_5:p_1", 5, "Social scoring shall be prohibited."),
        _sample_result("eu_ai_act:art_99", 99, "Administrative fines apply."),
    ]
    answer = CitedAnswer(
        answer="Social scoring is prohibited under Article 5.",
        citations=[
            Citation(chunk_id="eu_ai_act:art_5:p_1", quote="Social scoring shall be prohibited.")
        ],
        has_sufficient_evidence=True,
    )

    assert validate_citations(answer, results) == []


def test_validate_citations_detects_and_deduplicates_hallucinated_chunk_ids() -> None:
    results = [
        _sample_result("eu_ai_act:art_5:p_1", 5, "Social scoring shall be prohibited."),
    ]
    answer = CitedAnswer(
        answer="Claim referencing nonexistent articles.",
        citations=[
            Citation(chunk_id="eu_ai_act:art_5:p_1", quote="Social scoring shall be prohibited."),
            Citation(chunk_id="eu_ai_act:art_999", quote="Invented quote 1"),
            Citation(chunk_id="eu_ai_act:art_999", quote="Invented quote 2"),
            Citation(chunk_id="gdpr:art_404", quote="Another invented quote"),
        ],
        has_sufficient_evidence=True,
    )

    assert validate_citations(answer, results) == ["eu_ai_act:art_999", "gdpr:art_404"]
