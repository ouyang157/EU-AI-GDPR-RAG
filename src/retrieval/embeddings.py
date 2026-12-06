"""Local ONNX dense embedding wrapper powered by FastEmbed."""

from typing import Any

from fastembed import TextEmbedding

DEFAULT_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIM = 384


class EmbeddingClient:
    """Wraps FastEmbed TextEmbedding for local ONNX dense vector generation.

    Accepts an optional pre-built ``model`` instance for fast, offline unit testing.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        model: Any | None = None,
    ) -> None:
        self.model_name = model_name
        self._model = model if model is not None else TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Encode a batch of chunk texts into dense float vectors."""
        if not texts:
            return []
        raw_vectors = self._model.embed(texts)
        return [v.tolist() for v in raw_vectors]

    def embed_query(self, query: str) -> list[float]:
        """Encode a single non-empty search query into a dense float vector."""
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query must not be empty")
        return self.embed_documents([cleaned])[0]
