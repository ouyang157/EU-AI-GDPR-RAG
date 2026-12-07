"""Golden dataset loader and deterministic IR retrieval metrics (Recall@K, MRR@K)."""

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from src.retrieval.vector_store import SearchResult

DEFAULT_GOLDEN_DATASET_PATH = Path("eval/golden_dataset.json")
EvalCategory = Literal["eu_ai_act", "gdpr", "cross_regulation", "out_of_scope"]


class EvalCase(BaseModel):
    """Single benchmark test case for retrieval and generation evaluation."""

    id: str = Field(min_length=1)
    query: str = Field(min_length=1)
    category: EvalCategory
    expected_articles: list[str] = Field(default_factory=list)
    expect_abstention: bool = False


def load_golden_dataset(path: Path = DEFAULT_GOLDEN_DATASET_PATH) -> list[EvalCase]:
    """Load and validate Golden Dataset cases from JSON."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    return [EvalCase.model_validate(item) for item in raw]


def result_article_key(result: SearchResult) -> str:
    """Normalize a SearchResult chunk into an article-level key (e.g. 'eu_ai_act:art_5')."""
    # Article-level keys remain invariant when experimenting with different chunk sizes.
    return f"{result.chunk.regulation.value}:art_{result.chunk.article_number}"


def recall_at_k(retrieved_articles: list[str], expected_articles: list[str], k: int) -> float:
    """Compute fraction of expected articles present within the top-k retrieved articles."""
    if not expected_articles:
        return 1.0
    expected_set = set(expected_articles)
    retrieved_set = set(retrieved_articles[:k])
    hits = len(retrieved_set.intersection(expected_set))
    return hits / len(expected_set)


def reciprocal_rank_at_k(
    retrieved_articles: list[str],
    expected_articles: list[str],
    k: int,
) -> float:
    """Compute Reciprocal Rank (1 / rank) of the first relevant article within top-k."""
    if not expected_articles:
        return 0.0
    expected_set = set(expected_articles)
    for rank, article in enumerate(retrieved_articles[:k], start=1):
        if article in expected_set:
            return 1.0 / rank
    return 0.0
