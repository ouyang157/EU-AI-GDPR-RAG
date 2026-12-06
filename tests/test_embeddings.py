"""Offline unit tests for the FastEmbed EmbeddingClient wrapper."""

from collections.abc import Iterator

import numpy as np
import pytest

from src.retrieval.embeddings import EMBEDDING_DIM, EmbeddingClient


class _FakeFastEmbedModel:
    """Deterministic fake matching fastembed.TextEmbedding.embed() generator interface."""

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> Iterator[np.ndarray]:
        self.calls.append(texts)
        for idx, _ in enumerate(texts):
            yield np.ones(EMBEDDING_DIM, dtype=np.float32) * (idx + 1)


def test_embed_query_rejects_blank_query() -> None:
    client = EmbeddingClient(model=_FakeFastEmbedModel())
    with pytest.raises(ValueError, match="Query must not be empty"):
        client.embed_query("   \n\t ")


def test_embed_documents_returns_empty_list_for_empty_input() -> None:
    fake_model = _FakeFastEmbedModel()
    client = EmbeddingClient(model=fake_model)

    assert client.embed_documents([]) == []
    assert fake_model.calls == []


def test_embed_documents_converts_numpy_vectors_to_python_float_lists() -> None:
    fake_model = _FakeFastEmbedModel()
    client = EmbeddingClient(model=fake_model)

    vectors = client.embed_documents(["first chunk", "second chunk"])

    assert len(vectors) == 2
    assert all(isinstance(vec, list) for vec in vectors)
    assert all(len(vec) == EMBEDDING_DIM for vec in vectors)
    assert all(isinstance(val, float) for val in vectors[0])
    assert vectors[0][0] == pytest.approx(1.0)
    assert vectors[1][0] == pytest.approx(2.0)


def test_embed_query_returns_single_vector() -> None:
    fake_model = _FakeFastEmbedModel()
    client = EmbeddingClient(model=fake_model)

    vector = client.embed_query("  What is an AI system?  ")

    assert isinstance(vector, list)
    assert len(vector) == EMBEDDING_DIM
    assert all(isinstance(val, float) for val in vector)
    assert fake_model.calls == [["What is an AI system?"]]
