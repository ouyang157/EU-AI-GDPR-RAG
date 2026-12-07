"""Unit tests for Golden Dataset loading and IR evaluation metrics."""

import pytest

from eval.metrics import (
    load_golden_dataset,
    recall_at_k,
    reciprocal_rank_at_k,
    result_article_key,
)
from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.vector_store import SearchResult


def test_load_golden_dataset_validates_all_18_cases() -> None:
    cases = load_golden_dataset()

    assert len(cases) == 18
    abstentions = [c for c in cases if c.expect_abstention]
    in_domain = [c for c in cases if not c.expect_abstention]
    assert len(abstentions) == 2
    assert len(in_domain) == 16
    assert all(len(c.expected_articles) >= 1 for c in in_domain)


def test_result_article_key_normalizes_subchunks_to_article_level() -> None:
    chunk = ArticleChunk(
        chunk_id="eu_ai_act:art_5:p_2",
        regulation=RegulationId.EU_AI_ACT,
        celex_id="32024R1689",
        article_number=5,
        article_title="Prohibited AI practices",
        paragraph_ref="part_2",
        text="Prohibited AI practices text.",
    )
    res = SearchResult(chunk_id=chunk.chunk_id, score=0.03, chunk=chunk, source="hybrid")
    assert result_article_key(res) == "eu_ai_act:art_5"


def test_recall_at_k_handles_full_partial_duplicates_and_cutoff() -> None:
    expected = ["eu_ai_act:art_99", "gdpr:art_83"]

    assert recall_at_k(["eu_ai_act:art_99", "gdpr:art_83"], expected, k=2) == 1.0
    assert recall_at_k(["eu_ai_act:art_99", "eu_ai_act:art_99"], expected, k=2) == 0.5
    assert recall_at_k(["gdpr:art_4", "eu_ai_act:art_99"], expected, k=1) == 0.0
    assert recall_at_k(["gdpr:art_4"], [], k=3) == 1.0


def test_reciprocal_rank_at_k_finds_first_relevant_position() -> None:
    expected = ["gdpr:art_17"]

    assert reciprocal_rank_at_k(["gdpr:art_17", "gdpr:art_4"], expected, k=3) == 1.0
    assert reciprocal_rank_at_k(
        ["gdpr:art_4", "gdpr:art_6", "gdpr:art_17"], expected, k=3
    ) == pytest.approx(1.0 / 3.0)
    assert (
        reciprocal_rank_at_k(
            ["gdpr:art_4", "gdpr:art_6", "gdpr:art_9", "gdpr:art_17"], expected, k=3
        )
        == 0.0
    )
    assert reciprocal_rank_at_k(["gdpr:art_4"], expected, k=3) == 0.0
    assert reciprocal_rank_at_k(["gdpr:art_17"], [], k=3) == 0.0
