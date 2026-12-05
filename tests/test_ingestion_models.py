"""Unit tests for ingestion data contracts and text normalization."""

import pytest
from pydantic import ValidationError

from src.ingestion.models import ArticleChunk, ParsedArticle, RegulationId, normalize_legal_text


def test_normalize_legal_text_cleans_nbsp_and_extra_spaces() -> None:
    raw = "Article\xa01\n\n\n1.\xa0\xa0\xa0The  purpose\tof this Regulation."
    assert normalize_legal_text(raw) == "Article 1\n\n1. The purpose of this Regulation."


def test_article_chunk_derives_char_count_and_roundtrips_json() -> None:
    chunk = ArticleChunk(
        chunk_id="eu_ai_act:art_1",
        regulation=RegulationId.EU_AI_ACT,
        celex_id="32024R1689",
        chapter_id="cpt_I",
        chapter_title="GENERAL\xa0PROVISIONS",
        article_number=1,
        article_title="Subject\xa0matter",
        text="1.\xa0\xa0\xa0The purpose of this Regulation...",
    )

    assert chunk.chapter_title == "GENERAL PROVISIONS"
    assert chunk.article_title == "Subject matter"
    assert chunk.text == "1. The purpose of this Regulation..."
    assert chunk.char_count == len(chunk.text)

    restored = ArticleChunk.model_validate_json(chunk.model_dump_json())
    assert restored == chunk


def test_article_chunk_rejects_empty_text_or_invalid_article_number() -> None:
    with pytest.raises(ValidationError):
        ArticleChunk(
            chunk_id="gdpr:art_1",
            regulation=RegulationId.GDPR,
            celex_id="32016R0679",
            article_number=1,
            article_title="Subject-matter and objectives",
            text=" \xa0\n ",
        )

    with pytest.raises(ValidationError):
        ArticleChunk(
            chunk_id="gdpr:art_0",
            regulation=RegulationId.GDPR,
            celex_id="32016R0679",
            article_number=0,
            article_title="Invalid",
            text="Valid text",
        )


def test_parsed_article_cleans_paragraphs_and_rejects_empty_list() -> None:
    article = ParsedArticle(
        regulation=RegulationId.GDPR,
        celex_id="32016R0679",
        article_number=4,
        article_title="Definitions",
        paragraphs=["(1)\xa0'personal data' means...", "   ", "(2) 'processing' means..."],
    )

    assert len(article.paragraphs) == 2
    assert article.full_text == "(1) 'personal data' means...\n(2) 'processing' means..."

    with pytest.raises(ValidationError):
        ParsedArticle(
            regulation=RegulationId.GDPR,
            celex_id="32016R0679",
            article_number=4,
            article_title="Definitions",
            paragraphs=[" \xa0 "],
        )
