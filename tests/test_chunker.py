"""Unit and corpus integration tests for hierarchical structural chunking."""

from pathlib import Path

import pytest

from src.ingestion.chunker import _pack_blocks, chunk_article, chunk_articles
from src.ingestion.models import ParsedArticle, RegulationId
from src.ingestion.parser import parse_regulation_html

AI_ACT_HTML = Path("data/raw/eu_ai_act_2024_1689.html")
GDPR_HTML = Path("data/raw/gdpr_2016_679.html")


def test_pack_blocks_groups_short_blocks_and_splits_at_limit() -> None:
    blocks = ["aaa", "bbb", "cccc", "dd"]
    assert _pack_blocks(blocks, max_chars=7) == ["aaa\nbbb", "cccc\ndd"]


def test_chunk_article_keeps_short_article_intact() -> None:
    article = ParsedArticle(
        regulation=RegulationId.EU_AI_ACT,
        celex_id="32024R1689",
        chapter_id="cpt_I",
        chapter_title="CHAPTER I - GENERAL PROVISIONS",
        article_number=1,
        article_title="Subject matter",
        paragraphs=["1. First paragraph.", "2. Second paragraph."],
    )

    chunks = chunk_article(article, max_chars=2000)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.chunk_id == "eu_ai_act:art_1"
    assert chunk.paragraph_ref is None
    expected_header = (
        "[Regulation (EU) 2024/1689 (EU AI Act) | "
        "CHAPTER I - GENERAL PROVISIONS | Article 1 - Subject matter]"
    )
    assert chunk.text.startswith(expected_header)
    assert "1. First paragraph.\n2. Second paragraph." in chunk.text


def test_chunk_article_packs_long_article_into_deterministic_parts() -> None:
    article = ParsedArticle(
        regulation=RegulationId.GDPR,
        celex_id="32016R0679",
        chapter_id="cpt_I",
        chapter_title="CHAPTER I - General provisions",
        article_number=4,
        article_title="Definitions",
        paragraphs=[
            "(1) 'personal data' means any information.",
            "(2) 'processing' means any operation.",
            "(3) 'profiling' means automated processing.",
        ],
    )

    chunks = chunk_article(article, max_chars=60)

    assert len(chunks) >= 2
    assert [c.chunk_id for c in chunks] == [
        f"gdpr:art_4:p_{idx}" for idx in range(1, len(chunks) + 1)
    ]
    assert [c.paragraph_ref for c in chunks] == [f"part_{idx}" for idx in range(1, len(chunks) + 1)]
    for chunk in chunks:
        assert chunk.text.startswith(
            "[Regulation (EU) 2016/679 (GDPR) | "
            "CHAPTER I - General provisions | Article 4 - Definitions]"
        )


def test_chunk_article_splits_oversized_paragraph_preserving_intro() -> None:
    intro = "1. The following practices shall be prohibited:"
    giant_paragraph = (
        f"{intro} "
        "(a) deploying subliminal techniques beyond a person's consciousness; "
        "(b) exploiting vulnerabilities of a natural person due to age or disability; "
        "(c) evaluating or classifying natural persons based on social behaviour."
    )
    article = ParsedArticle(
        regulation=RegulationId.EU_AI_ACT,
        celex_id="32024R1689",
        chapter_id="cpt_II",
        chapter_title="CHAPTER II - PROHIBITED AI PRACTICES",
        article_number=5,
        article_title="Prohibited AI practices",
        paragraphs=[giant_paragraph],
    )

    chunks = chunk_article(article, max_chars=140)

    assert len(chunks) == 3
    for chunk in chunks:
        assert intro in chunk.text
        assert chunk.text.startswith(
            "[Regulation (EU) 2024/1689 (EU AI Act) | "
            "CHAPTER II - PROHIBITED AI PRACTICES | Article 5 - Prohibited AI practices]"
        )


@pytest.mark.skipif(not AI_ACT_HTML.is_file(), reason="EU AI Act raw HTML not present")
def test_chunk_real_eu_ai_act_articles() -> None:
    articles = parse_regulation_html(AI_ACT_HTML, RegulationId.EU_AI_ACT)
    chunks = chunk_articles(articles, max_chars=2000)

    assert len(chunks) > 113
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {c.article_number for c in chunks} == set(range(1, 114))


@pytest.mark.skipif(not GDPR_HTML.is_file(), reason="GDPR raw HTML not present")
def test_chunk_real_gdpr_articles() -> None:
    articles = parse_regulation_html(GDPR_HTML, RegulationId.GDPR)
    chunks = chunk_articles(articles, max_chars=2000)

    assert len(chunks) > 99
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert {c.article_number for c in chunks} == set(range(1, 100))
