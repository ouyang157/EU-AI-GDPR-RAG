"""Retrieval and generation evaluation runner over the Golden Dataset."""

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from pydantic import BaseModel

from eval.metrics import (
    DEFAULT_GOLDEN_DATASET_PATH,
    EvalCase,
    load_golden_dataset,
    recall_at_k,
    reciprocal_rank_at_k,
    result_article_key,
)
from src.generation.generator import GeminiGenerator, RAGPipeline
from src.ingestion.pipeline import DEFAULT_OUTPUT_PATH, load_chunks_json
from src.retrieval.hybrid import RetrievalMode
from src.retrieval.index import build_retriever
from src.retrieval.vector_store import DEFAULT_LOCAL_PATH

DEFAULT_MODES: list[RetrievalMode] = ["dense", "bm25", "hybrid"]


class ModeSummary(BaseModel):
    """Aggregated retrieval metrics for a single retrieval mode."""

    mode: RetrievalMode
    num_cases: int
    recall_at_3: float
    recall_at_5: float
    mrr_at_5: float
    avg_latency_ms: float
    misses_at_5: list[str]


class GenerationSummary(BaseModel):
    """Aggregated groundedness and abstention metrics for end-to-end generation."""

    num_in_domain: int
    num_out_of_scope: int
    valid_citation_rate: float
    abstention_accuracy: float
    avg_latency_ms: float
    hallucinated_cases: list[str]


def evaluate_retrieval(
    retriever: Any,
    cases: list[EvalCase],
    modes: list[RetrievalMode] | None = None,
    top_k: int = 5,
) -> list[ModeSummary]:
    """Benchmark retrieval modes over all in-domain Golden Dataset cases."""
    active_modes = modes or DEFAULT_MODES
    in_domain = [case for case in cases if not case.expect_abstention]
    if not in_domain:
        raise ValueError("Golden Dataset must contain at least one in-domain case")

    summaries: list[ModeSummary] = []
    for mode in active_modes:
        r3_scores: list[float] = []
        r5_scores: list[float] = []
        mrr_scores: list[float] = []
        latencies: list[float] = []
        misses: list[str] = []

        for case in in_domain:
            start = time.perf_counter()
            results = retriever.search(case.query, top_k=top_k, mode=mode)
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            latencies.append(elapsed_ms)

            article_keys = [result_article_key(r) for r in results]
            r3 = recall_at_k(article_keys, case.expected_articles, k=3)
            r5 = recall_at_k(article_keys, case.expected_articles, k=5)
            rr5 = reciprocal_rank_at_k(article_keys, case.expected_articles, k=5)

            r3_scores.append(r3)
            r5_scores.append(r5)
            mrr_scores.append(rr5)
            if r5 < 1.0:
                misses.append(case.id)

        n = len(in_domain)
        summaries.append(
            ModeSummary(
                mode=mode,
                num_cases=n,
                recall_at_3=round(sum(r3_scores) / n, 4),
                recall_at_5=round(sum(r5_scores) / n, 4),
                mrr_at_5=round(sum(mrr_scores) / n, 4),
                avg_latency_ms=round(sum(latencies) / n, 2),
                misses_at_5=misses,
            )
        )
    return summaries


def evaluate_generation(
    pipeline: RAGPipeline,
    cases: list[EvalCase],
    top_k: int = 5,
    mode: RetrievalMode = "hybrid",
    delay_seconds: float = 0.0,
) -> GenerationSummary:
    """Evaluate citation faithfulness and out-of-scope abstention end-to-end."""
    in_domain_total = 0
    valid_citations_count = 0
    oos_total = 0
    correct_abstentions = 0
    latencies: list[float] = []
    hallucinated_cases: list[str] = []

    for idx, case in enumerate(cases):
        if idx > 0 and delay_seconds > 0:
            time.sleep(delay_seconds)

        res = pipeline.answer(case.query, top_k=top_k, mode=mode)
        latencies.append(res.latency_ms)
        print(
            f"  [{idx + 1}/{len(cases)}] {case.id} | "
            f"sufficient={res.answer.has_sufficient_evidence} | "
            f"invalid_cites={len(res.invalid_citations)} | {res.latency_ms}ms"
        )

        if res.invalid_citations:
            hallucinated_cases.append(case.id)

        if case.expect_abstention:
            oos_total += 1
            if not res.answer.has_sufficient_evidence:
                correct_abstentions += 1
        else:
            in_domain_total += 1
            if not res.invalid_citations:
                valid_citations_count += 1

    valid_rate = round(valid_citations_count / in_domain_total, 4) if in_domain_total else 1.0
    abstention_acc = round(correct_abstentions / oos_total, 4) if oos_total else 1.0
    avg_latency = round(sum(latencies) / len(latencies), 2) if latencies else 0.0

    return GenerationSummary(
        num_in_domain=in_domain_total,
        num_out_of_scope=oos_total,
        valid_citation_rate=valid_rate,
        abstention_accuracy=abstention_acc,
        avg_latency_ms=avg_latency,
        hallucinated_cases=hallucinated_cases,
    )


def format_retrieval_table(summaries: list[ModeSummary]) -> str:
    """Format retrieval benchmark summaries as a Markdown comparison table."""
    lines = [
        "| Mode | Recall@3 | Recall@5 | MRR@5 | Avg Latency (ms) | Misses@5 |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for s in summaries:
        misses = ", ".join(s.misses_at_5) if s.misses_at_5 else "None"
        lines.append(
            f"| {s.mode} | {s.recall_at_3:.4f} | {s.recall_at_5:.4f} | "
            f"{s.mrr_at_5:.4f} | {s.avg_latency_ms:.2f} | {misses} |"
        )
    return "\n".join(lines)


def main() -> None:
    """CLI entrypoint for running retrieval (and optional generation) benchmarks."""
    load_dotenv()

    parser = argparse.ArgumentParser(description="Evaluate EU AI-RGPD RAG on the Golden Dataset.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_GOLDEN_DATASET_PATH)
    parser.add_argument("--chunks", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--qdrant-url", type=str, default=os.getenv("QDRANT_URL"))
    parser.add_argument("--qdrant-path", type=Path, default=DEFAULT_LOCAL_PATH)
    parser.add_argument(
        "--with-generation",
        action="store_true",
        help="Also run Gemini end-to-end citation and abstention evaluation.",
    )
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument(
        "--delay-seconds",
        type=float,
        default=4.5,
        help="Pause between Gemini calls to stay within free-tier RPM limits (default: 4.5s).",
    )
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args()

    cases = load_golden_dataset(args.dataset)
    chunks = load_chunks_json(args.chunks)
    retriever = build_retriever(chunks, qdrant_url=args.qdrant_url, qdrant_path=args.qdrant_path)

    try:
        retrieval_summaries = evaluate_retrieval(retriever, cases)
        print("\n=== Retrieval Benchmark (in-domain cases) ===")
        print(format_retrieval_table(retrieval_summaries))

        report: dict[str, Any] = {
            "retrieval": [s.model_dump() for s in retrieval_summaries],
        }

        if args.with_generation:
            generator = GeminiGenerator(model=args.model)
            pipeline = RAGPipeline(retriever=retriever, generator=generator)
            gen_summary = evaluate_generation(
                pipeline,
                cases,
                delay_seconds=args.delay_seconds,
            )
            report["generation"] = gen_summary.model_dump()
            print("\n=== Generation Benchmark (hybrid) ===")
            print(gen_summary.model_dump_json(indent=2))

        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"\nSaved evaluation report to {args.output_json}")
    finally:
        retriever.vector_store.client.close()


if __name__ == "__main__":
    main()
