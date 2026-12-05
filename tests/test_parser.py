"""Unit and corpus integration tests for EUR-Lex HTML parser."""

from pathlib import Path

import pytest

from src.ingestion.models import RegulationId
from src.ingestion.parser import parse_regulation_html

AI_ACT_HTML = Path("data/raw/eu_ai_act_2024_1689.html")
GDPR_HTML = Path("data/raw/gdpr_2016_679.html")


def test_parse_regulation_html_handles_tables_footnotes_and_breadcrumbs(tmp_path: Path) -> None:
    sample_html = """<?xml version="1.0" encoding="UTF-8"?>
    <html><body>
      <div id="cpt_III">
        <p class="oj-ti-section-1">CHAPTER\xa0III</p>
        <div class="eli-title"><p>HIGH-RISK AI SYSTEMS</p></div>
        <div id="cpt_III.sct_1">
          <p class="oj-ti-section-1">SECTION\xa01</p>
          <div class="eli-title"><p>Classification rules</p></div>
          <div class="eli-subdivision" id="art_6">
            <p class="oj-ti-art">Article\xa06</p>
            <div class="eli-title"><p class="oj-sti-art">Classification`</p></div>
            <p class="oj-normal">
              1.\xa0Rules apply<a href="#ntr57">(<span class="oj-super oj-note-tag">57</span>)</a>.
            </p>
            <table><tr><td>(a)</td><td>first condition</td></tr></table>
          </div>
        </div>
      </div>
    </body></html>
    """
    html_file = tmp_path / "sample.html"
    html_file.write_text(sample_html, encoding="utf-8")

    articles = parse_regulation_html(html_file, RegulationId.EU_AI_ACT)

    assert len(articles) == 1
    art = articles[0]
    assert art.regulation == RegulationId.EU_AI_ACT
    assert art.celex_id == "32024R1689"
    assert art.chapter_id == "cpt_III.sct_1"
    assert (
        art.chapter_title == "CHAPTER III - HIGH-RISK AI SYSTEMS > SECTION 1 - Classification rules"
    )
    assert art.article_number == 6
    assert art.article_title == "Classification"
    assert art.paragraphs == ["1. Rules apply.", "(a) first condition"]


@pytest.mark.skipif(not AI_ACT_HTML.is_file(), reason="EU AI Act raw HTML not present")
def test_parse_real_eu_ai_act_extracts_all_113_articles() -> None:
    articles = parse_regulation_html(AI_ACT_HTML, RegulationId.EU_AI_ACT)

    assert len(articles) == 113
    assert [a.article_number for a in articles] == list(range(1, 114))
    assert articles[0].article_title == "Subject matter"

    art3 = articles[2]
    assert art3.article_number == 3
    assert art3.article_title == "Definitions"
    assert any(p.startswith("(1) ‘AI system’") for p in art3.paragraphs)

    art6 = articles[5]
    assert art6.chapter_id == "cpt_III.sct_1"
    assert art6.chapter_title == (
        "CHAPTER III - HIGH-RISK AI SYSTEMS > SECTION 1 - Classification of AI systems as high-risk"
    )

    art78 = articles[77]
    assert "of the European Parliament and of the Council;" in art78.full_text
    assert "(57)" not in art78.full_text


@pytest.mark.skipif(not GDPR_HTML.is_file(), reason="GDPR raw HTML not present")
def test_parse_real_gdpr_extracts_all_99_articles() -> None:
    articles = parse_regulation_html(GDPR_HTML, RegulationId.GDPR)

    assert len(articles) == 99
    assert [a.article_number for a in articles] == list(range(1, 100))

    art4 = articles[3]
    assert art4.article_number == 4
    assert art4.article_title == "Definitions"
    assert any(p.startswith("(1) ‘personal data’") for p in art4.paragraphs)
    assert any(
        "of the European Parliament and of the Council;" in p
        for p in art4.paragraphs
        if "2015/1535" in p
    )
