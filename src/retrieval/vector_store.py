"""Qdrant vector store wrapper supporting container, local disk, and in-memory modes."""

import uuid
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from src.ingestion.models import ArticleChunk, RegulationId
from src.retrieval.embeddings import EMBEDDING_DIM

DEFAULT_COLLECTION = "eu_legal_chunks"
DEFAULT_LOCAL_PATH = Path("qdrant_storage")


class SearchResult(BaseModel):
    """Unified retrieval result shared across dense, BM25, and hybrid searchers."""

    chunk_id: str
    score: float
    chunk: ArticleChunk
    source: Literal["dense", "bm25", "hybrid"]


def chunk_id_to_uuid(chunk_id: str) -> str:
    """Map a deterministic string chunk_id to a stable UUIDv5 for Qdrant point IDs."""
    # Qdrant only accepts unsigned integers or UUIDs as point IDs; UUIDv5 guarantees the
    # same chunk_id always maps to the exact same UUID so upserts remain idempotent.
    return str(uuid.uuid5(uuid.NAMESPACE_URL, chunk_id))


class QdrantVectorStore:
    """Manages Qdrant collection lifecycle, idempotent upserts, and filtered vector search."""

    def __init__(
        self,
        collection_name: str = DEFAULT_COLLECTION,
        vector_size: int = EMBEDDING_DIM,
        url: str | None = None,
        path: str | Path | None = None,
        client: QdrantClient | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.vector_size = vector_size

        if client is not None:
            self.client = client
        elif url:
            self.client = QdrantClient(url=url)
        elif str(path) == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(path=str(path or DEFAULT_LOCAL_PATH))

    def ensure_collection(self) -> None:
        """Create the Qdrant collection with Cosine distance if it does not exist yet."""
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=self.vector_size, distance=Distance.COSINE),
            )

    def count(self) -> int:
        """Return exact number of indexed points in the collection (0 if missing)."""
        if not self.client.collection_exists(self.collection_name):
            return 0
        return self.client.count(collection_name=self.collection_name, exact=True).count

    def upsert_chunks(self, chunks: list[ArticleChunk], vectors: list[list[float]]) -> int:
        """Index chunks and their dense vectors into Qdrant idempotently."""
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have the same length")
        if not chunks:
            return 0
        self.ensure_collection()
        points = [
            PointStruct(
                id=chunk_id_to_uuid(c.chunk_id),
                vector=v,
                payload=c.model_dump(mode="json"),
            )
            for c, v in zip(chunks, vectors, strict=True)
        ]

        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(points)

    def search(
        self,
        query_vector: list[float],
        top_k: int = 5,
        regulation: RegulationId | None = None,
        article_number: int | None = None,
    ) -> list[SearchResult]:
        """Search Qdrant by cosine similarity with optional regulation and article filters."""
        conditions: list[FieldCondition] = []
        if regulation is not None:
            conditions.append(
                FieldCondition(key="regulation", match=MatchValue(value=regulation.value))
            )
        if article_number is not None:
            conditions.append(
                FieldCondition(key="article_number", match=MatchValue(value=article_number))
            )
        query_filter = Filter(must=conditions) if conditions else None

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            query_filter=query_filter,
            limit=top_k,
        )
        search_results = []
        for point in response.points:
            chunk = ArticleChunk.model_validate(point.payload)
            search_results.append(
                SearchResult(
                    chunk_id=chunk.chunk_id,
                    score=float(point.score),
                    chunk=chunk,
                    source="dense",
                )
            )
        return search_results
