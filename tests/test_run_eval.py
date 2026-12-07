"""Offline unit tests for the retrieval and generation benchmark runner."""

import pytest

from eval.metrics import EvalCase
from eval.run_eval import evaluate_retrieval, format_retrieval_table
from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.vector_store import SearchResult


def _result(regulation: RegulationId, article_number: int) -> SearchResult:
    chunk_id = f"{regulation.value}:art_{article_number}"
    chunk = ArticleChunk(
        chunk_id=chunk_id,
        regulation=regulation,
        celex_id="32024R1689" if regulation == RegulationId.EU_AI_ACT else "32016R0679",
        article_number=article_number,
        article_title=f"Article {article_number}",
        text=f"Sample text for {chunk_id}",
    )
    return SearchResult(chunk_id=chunk_id, score=0.9, chunk=chunk, source="hybrid")


class _FakeModeRetriever:
    def search(self, query: str, top_k: int = 5, mode: str = "hybrid") -> list[SearchResult]:
        if mode == "dense":
            return [_result(RegulationId.EU_AI_ACT, 5), _result(RegulationId.GDPR, 17)]
        if mode == "bm25":
            return [_result(RegulationId.EU_AI_ACT, 99), _result(RegulationId.EU_AI_ACT, 5)]
        return [_result(RegulationId.EU_AI_ACT, 5), _result(RegulationId.GDPR, 17)]


def test_evaluate_retrieval_aggregates_metrics_and_formats_table() -> None:
    cases = [
        EvalCase(
            id="ai_01",
            query="Social scoring?",
            category="eu_ai_act",
            expected_articles=["eu_ai_act:art_5"],
        ),
        EvalCase(
            id="gdpr_01",
            query="Delete data?",
            category="gdpr",
            expected_articles=["gdpr:art_17"],
        ),
        EvalCase(
            id="oos_01",
            query="Spanish tax rate?",
            category="out_of_scope",
            expected_articles=[],
            expect_abstention=True,
        ),
    ]

    summaries = evaluate_retrieval(_FakeModeRetriever(), cases, modes=["dense", "bm25"])

    assert len(summaries) == 2
    dense_summary, bm25_summary = summaries
    assert dense_summary.num_cases == 2
    assert dense_summary.recall_at_5 == 1.0
    assert dense_summary.mrr_at_5 == pytest.approx(0.75)
    assert dense_summary.misses_at_5 == []

    assert bm25_summary.recall_at_5 == 0.5
    assert bm25_summary.mrr_at_5 == pytest.approx(0.25)
    assert bm25_summary.misses_at_5 == ["gdpr_01"]

    table = format_retrieval_table(summaries)
    assert "| Mode | Recall@3 | Recall@5 | MRR@5 | Avg Latency (ms) | Misses@5 |" in table
    assert "| dense | 1.0000 | 1.0000 | 0.7500 |" in table
    assert "| bm25 | 0.5000 | 0.5000 | 0.2500 |" in table
