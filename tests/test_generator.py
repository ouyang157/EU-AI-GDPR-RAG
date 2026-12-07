"""Offline unit tests for GeminiGenerator and RAGPipeline orchestration."""

from types import SimpleNamespace
from typing import Any

import pytest

from src.generation.generator import GeminiGenerator, RAGPipeline
from src.generation.prompts import SYSTEM_PROMPT, Citation, CitedAnswer
from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.vector_store import SearchResult


def _sample_result(chunk_id: str, text: str) -> SearchResult:
    chunk = ArticleChunk(
        chunk_id=chunk_id,
        regulation=RegulationId.EU_AI_ACT,
        celex_id="32024R1689",
        article_number=5,
        article_title="Prohibited AI practices",
        text=text,
    )
    return SearchResult(chunk_id=chunk_id, score=0.03, chunk=chunk, source="hybrid")


class _FakeModelsAPI:
    def __init__(self, response_text: str) -> None:
        self._response_text = response_text
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, *, model: str, contents: str, config: Any) -> SimpleNamespace:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return SimpleNamespace(text=self._response_text, parsed=None)


class _FakeGenAIClient:
    def __init__(self, response_text: str) -> None:
        self.models = _FakeModelsAPI(response_text)


class _FakeRetriever:
    def __init__(self, results: list[SearchResult]) -> None:
        self._results = results
        self.calls: list[dict[str, Any]] = []

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        regulation: RegulationId | None = None,
        article_number: int | None = None,
    ) -> list[SearchResult]:
        self.calls.append(
            {
                "query": query,
                "top_k": top_k,
                "mode": mode,
                "regulation": regulation,
                "article_number": article_number,
            }
        )
        return self._results


class _FakeGenerator:
    def __init__(self, answer: CitedAnswer) -> None:
        self._answer = answer

    def generate(self, query: str, results: list[SearchResult]) -> CitedAnswer:
        return self._answer


def test_gemini_generator_requires_api_key_when_no_client_injected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        GeminiGenerator()


def test_gemini_generator_parses_structured_json_response() -> None:
    expected = CitedAnswer(
        answer="Social scoring is prohibited under Article 5.",
        citations=[
            Citation(chunk_id="eu_ai_act:art_5:p_1", quote="Social scoring shall be prohibited.")
        ],
        has_sufficient_evidence=True,
    )
    fake_client = _FakeGenAIClient(expected.model_dump_json())
    generator = GeminiGenerator(model="gemini-test", client=fake_client)
    results = [_sample_result("eu_ai_act:art_5:p_1", "Social scoring shall be prohibited.")]

    actual = generator.generate("Is social scoring banned?", results)

    assert actual == expected
    call = fake_client.models.calls[0]
    assert call["model"] == "gemini-test"
    assert '<excerpt chunk_id="eu_ai_act:art_5:p_1">' in call["contents"]
    assert call["config"].temperature == 0.0
    assert call["config"].system_instruction == SYSTEM_PROMPT
    assert call["config"].response_schema is CitedAnswer


def test_rag_pipeline_answers_with_valid_citations_and_latency() -> None:
    results = [_sample_result("eu_ai_act:art_5:p_1", "Social scoring shall be prohibited.")]
    answer = CitedAnswer(
        answer="Social scoring is prohibited.",
        citations=[
            Citation(chunk_id="eu_ai_act:art_5:p_1", quote="Social scoring shall be prohibited.")
        ],
        has_sufficient_evidence=True,
    )
    retriever = _FakeRetriever(results)
    pipeline = RAGPipeline(retriever=retriever, generator=_FakeGenerator(answer))

    rag_res = pipeline.answer("Is social scoring prohibited?", top_k=3, mode="dense")

    assert rag_res.query == "Is social scoring prohibited?"
    assert rag_res.answer == answer
    assert rag_res.invalid_citations == []
    assert rag_res.latency_ms >= 0.0
    assert len(rag_res.retrieved_chunks) == 1
    assert retriever.calls[0]["mode"] == "dense"
    assert retriever.calls[0]["top_k"] == 3


def test_rag_pipeline_flags_hallucinated_citations_deterministically() -> None:
    results = [_sample_result("eu_ai_act:art_5:p_1", "Social scoring shall be prohibited.")]
    answer = CitedAnswer(
        answer="Claiming nonexistent article.",
        citations=[Citation(chunk_id="eu_ai_act:art_999", quote="Made up quote.")],
        has_sufficient_evidence=True,
    )
    pipeline = RAGPipeline(retriever=_FakeRetriever(results), generator=_FakeGenerator(answer))

    rag_res = pipeline.answer("Is social scoring prohibited?")

    assert rag_res.invalid_citations == ["eu_ai_act:art_999"]


class _FlakyModelsAPI:
    def __init__(self, response_text: str, fail_times: int = 2) -> None:
        self._response_text = response_text
        self._fail_times = fail_times
        self.attempts = 0

    def generate_content(self, *, model: str, contents: str, config: Any) -> SimpleNamespace:
        self.attempts += 1
        if self.attempts <= self._fail_times:
            raise RuntimeError("503 UNAVAILABLE: high demand")
        return SimpleNamespace(text=self._response_text, parsed=None)


class _FlakyGenAIClient:
    def __init__(self, response_text: str, fail_times: int = 2) -> None:
        self.models = _FlakyModelsAPI(response_text, fail_times=fail_times)


def test_gemini_generator_retries_transient_503_errors() -> None:
    expected = CitedAnswer(
        answer="Social scoring is prohibited under Article 5.",
        citations=[
            Citation(chunk_id="eu_ai_act:art_5:p_1", quote="Social scoring shall be prohibited.")
        ],
        has_sufficient_evidence=True,
    )
    flaky_client = _FlakyGenAIClient(expected.model_dump_json(), fail_times=2)
    generator = GeminiGenerator(
        model="gemini-test",
        client=flaky_client,
        max_retries=3,
        retry_base_delay=0.0,
    )
    results = [_sample_result("eu_ai_act:art_5:p_1", "Social scoring shall be prohibited.")]

    actual = generator.generate("Is social scoring banned?", results)

    assert actual == expected
    assert flaky_client.models.attempts == 3
