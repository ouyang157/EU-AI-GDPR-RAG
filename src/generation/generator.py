"""Gemini structured-output generator and end-to-end RAGPipeline orchestrator."""

import argparse
import os
import time
from pathlib import Path
from typing import Any, Protocol

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from src.generation.prompts import (
    SYSTEM_PROMPT,
    CitedAnswer,
    build_user_prompt,
    validate_citations,
)
from src.ingestion.models import RegulationId
from src.ingestion.pipeline import DEFAULT_OUTPUT_PATH, load_chunks_json
from src.retrieval.hybrid import RetrievalMode
from src.retrieval.index import build_retriever
from src.retrieval.vector_store import DEFAULT_LOCAL_PATH, SearchResult

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"


class GeneratorProtocol(Protocol):
    """Minimal interface allowing Gemini, Ollama, or fake generators to be swapped cleanly."""

    def generate(self, query: str, results: list[SearchResult]) -> CitedAnswer: ...


class RAGResponse(BaseModel):
    """Full end-to-end RAG response including retrieved evidence and citation audit."""

    query: str
    answer: CitedAnswer
    retrieved_chunks: list[SearchResult]
    invalid_citations: list[str]
    latency_ms: float


def _is_transient_api_error(exc: Exception) -> bool:
    """Detect temporary upstream API errors (503 high demand / 429 rate limit)."""
    if getattr(exc, "code", None) in {429, 503}:
        return True
    msg = str(exc).upper()
    return any(token in msg for token in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))


class GeminiGenerator:
    """Generates schema-enforced CitedAnswer responses using the google-genai SDK."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
        max_retries: int = 3,
        retry_base_delay: float = 2.0,
    ) -> None:
        self.model = model or os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL
        self.max_retries = max_retries
        self.retry_base_delay = retry_base_delay
        if client is not None:
            self._client = client
            return

        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError("GEMINI_API_KEY must be set via argument or environment variable")
        self._client = genai.Client(api_key=resolved_key)

    def generate(self, query: str, results: list[SearchResult]) -> CitedAnswer:
        """Call Gemini with SYSTEM_PROMPT and Structured Output constrained to CitedAnswer."""
        user_prompt = build_user_prompt(query, results)
        config = types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            temperature=0.0,
            response_mime_type="application/json",
            response_schema=CitedAnswer,
        )

        response: Any = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._client.models.generate_content(
                    model=self.model,
                    contents=user_prompt,
                    config=config,
                )
                break
            except Exception as exc:
                if _is_transient_api_error(exc) and attempt < self.max_retries:
                    time.sleep(self.retry_base_delay * (2**attempt))
                    continue
                raise

        parsed = getattr(response, "parsed", None)
        if isinstance(parsed, CitedAnswer):
            return parsed

        text = getattr(response, "text", None)
        if text:
            return CitedAnswer.model_validate_json(text)

        raise RuntimeError("Gemini returned an empty response")


class RAGPipeline:
    """Connects hybrid retrieval, structured generation, and citation verification."""

    def __init__(self, retriever: Any, generator: GeneratorProtocol) -> None:
        self.retriever = retriever
        self.generator = generator

    def answer(
        self,
        query: str,
        top_k: int = 5,
        mode: RetrievalMode = "hybrid",
        regulation: RegulationId | None = None,
        article_number: int | None = None,
    ) -> RAGResponse:
        """Retrieve relevant legal chunks, generate a cited answer, and audit citations."""
        start = time.perf_counter()
        results = self.retriever.search(
            query, top_k=top_k, mode=mode, regulation=regulation, article_number=article_number
        )
        cited_answer = self.generator.generate(query, results)
        invalid_citations = validate_citations(cited_answer, results)
        latency_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return RAGResponse(
            query=query,
            answer=cited_answer,
            retrieved_chunks=results,
            invalid_citations=invalid_citations,
            latency_ms=latency_ms,
        )


def main() -> None:
    """CLI entrypoint for end-to-end RAG question answering with citations."""
    load_dotenv()

    parser = argparse.ArgumentParser(description="Ask legal questions over EU AI Act and GDPR.")
    parser.add_argument("--query", type=str, required=True, help="Legal question in English.")
    parser.add_argument("--mode", choices=["hybrid", "dense", "bm25"], default="hybrid")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument(
        "--regulation",
        choices=[r.value for r in RegulationId],
        default=None,
    )
    parser.add_argument("--article", type=int, default=None)
    parser.add_argument("--model", type=str, default=None, help="Override GEMINI_MODEL.")
    parser.add_argument("--chunks", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--qdrant-url", type=str, default=os.getenv("QDRANT_URL"))
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_LOCAL_PATH)
    args = parser.parse_args()

    chunks = load_chunks_json(args.chunks)
    retriever = build_retriever(chunks, qdrant_url=args.qdrant_url, qdrant_path=args.qdrant_path)
    try:
        generator = GeminiGenerator(model=args.model)
        pipeline = RAGPipeline(retriever=retriever, generator=generator)

        reg_filter = RegulationId(args.regulation) if args.regulation else None
        mode: RetrievalMode = args.mode
        rag_res = pipeline.answer(
            args.query,
            top_k=args.top_k,
            mode=mode,
            regulation=reg_filter,
            article_number=args.article,
        )

        print(f"\nAnswer (sufficient_evidence={rag_res.answer.has_sufficient_evidence}):")
        print(rag_res.answer.answer)
        print("\nCitations:")
        for cite in rag_res.answer.citations:
            print(f"  - [{cite.chunk_id}] {cite.quote!r}")
        if rag_res.invalid_citations:
            print(f"\n[WARNING] Hallucinated chunk_ids detected: {rag_res.invalid_citations}")
        print(f"\nLatency: {rag_res.latency_ms} ms")
    finally:
        retriever.vector_store.client.close()


if __name__ == "__main__":
    main()
