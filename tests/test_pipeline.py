"""Unit and integration tests for the end-to-end ingestion pipeline."""

from pathlib import Path

import pytest

from src.ingestion.models import ArticleChunk, RegulationId
from src.ingestion.pipeline import (
    DEFAULT_SOURCES,
    load_chunks_json,
    run_ingestion,
    save_chunks_json,
)

AI_ACT_HTML = DEFAULT_SOURCES[RegulationId.EU_AI_ACT]
GDPR_HTML = DEFAULT_SOURCES[RegulationId.GDPR]


def test_save_and_load_chunks_json_roundtrip(tmp_path: Path) -> None:
    chunk = ArticleChunk(
        chunk_id="eu_ai_act:art_3:p_1",
        regulation=RegulationId.EU_AI_ACT,
        celex_id="32024R1689",
        chapter_id="cpt_I",
        chapter_title="CHAPTER I - GENERAL PROVISIONS",
        article_number=3,
        article_title="Definitions",
        paragraph_ref="part_1",
        text="[EU AI Act | Article 3 - Definitions]\n(1) ‘AI system’ means a machine-based system.",
    )
    out_file = tmp_path / "nested" / "chunks.json"

    save_chunks_json([chunk], out_file)

    raw_json = out_file.read_text(encoding="utf-8")
    assert "‘AI system’" in raw_json
    assert load_chunks_json(out_file) == [chunk]


def test_run_ingestion_builds_and_persists_chunks(tmp_path: Path) -> None:
    ai_html = tmp_path / "ai_act.html"
    gdpr_html = tmp_path / "gdpr.html"

    ai_html.write_text(
        """<html><body><div id="cpt_I">
        <p class="oj-ti-section-1">CHAPTER I</p>
        <div class="eli-title"><p>GENERAL PROVISIONS</p></div>
        <div class="eli-subdivision" id="art_1">
          <p class="oj-ti-art">Article 1</p>
          <div class="eli-title"><p class="oj-sti-art">Subject matter</p></div>
          <p class="oj-normal">1. AI Act purpose.</p>
        </div></div></body></html>""",
        encoding="utf-8",
    )
    gdpr_html.write_text(
        """<html><body><div id="cpt_I">
        <p class="oj-ti-section-1">CHAPTER I</p>
        <div class="eli-title"><p>General provisions</p></div>
        <div class="eli-subdivision" id="art_1">
          <p class="oj-ti-art">Article 1</p>
          <div class="eli-title"><p class="oj-sti-art">Subject-matter and objectives</p></div>
          <p class="oj-normal">1. GDPR purpose.</p>
        </div></div></body></html>""",
        encoding="utf-8",
    )

    out_file = tmp_path / "chunks.json"
    chunks = run_ingestion(
        {RegulationId.EU_AI_ACT: ai_html, RegulationId.GDPR: gdpr_html},
        out_file,
        max_chars=2000,
    )

    assert out_file.is_file()
    assert len(chunks) == 2
    assert {c.regulation for c in chunks} == {RegulationId.EU_AI_ACT, RegulationId.GDPR}
    assert load_chunks_json(out_file) == chunks


@pytest.mark.skipif(
    not (AI_ACT_HTML.is_file() and GDPR_HTML.is_file()),
    reason="Raw EUR-Lex HTMLs not present",
)
def test_run_ingestion_real_corpus_to_tmp_output(tmp_path: Path) -> None:
    out_file = tmp_path / "chunks.json"
    chunks = run_ingestion(DEFAULT_SOURCES, out_file, max_chars=2000)

    assert len(chunks) == 382
    assert load_chunks_json(out_file) == chunks
