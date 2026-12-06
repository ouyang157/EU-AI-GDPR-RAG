"""Unit tests for batch indexing into Qdrant."""

import numpy as np

from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.embeddings import EmbeddingClient
from src.retrieval.index import index_chunks
from src.retrieval.vector_store import QdrantVectorStore


class _FakeBatchEmbedModel:
    """Tracks batch sizes passed to fastembed.TextEmbedding.embed()."""

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    def embed(self, texts: list[str]):
        self.batch_sizes.append(len(texts))
        for idx, _ in enumerate(texts):
            yield np.array([1.0, float(idx), 0.0, 0.0], dtype=np.float32)


def test_index_chunks_batches_and_indexes_idempotently() -> None:
    chunks = [
        ArticleChunk(
            chunk_id=f"eu_ai_act:art_{i}",
            regulation=RegulationId.EU_AI_ACT,
            celex_id="32024R1689",
            article_number=i,
            article_title=f"Article {i}",
            text=f"Legal content for article {i}.",
        )
        for i in range(1, 6)
    ]
    fake_model = _FakeBatchEmbedModel()
    embedder = EmbeddingClient(model=fake_model)
    store = QdrantVectorStore(path=":memory:", vector_size=4)

    total = index_chunks(chunks, embedder, store, batch_size=2)

    assert total == 5
    assert store.count() == 5
    assert fake_model.batch_sizes == [2, 2, 1]
