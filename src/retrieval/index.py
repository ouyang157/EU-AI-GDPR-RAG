"""Batch indexing and interactive CLI search over Qdrant and BM25."""

import argparse
import os
from pathlib import Path

from src.ingestion.models import ArticleChunk, RegulationId
from src.ingestion.pipeline import DEFAULT_OUTPUT_PATH, load_chunks_json
from src.retrieval.bm25 import BM25Retriever
from src.retrieval.embeddings import EmbeddingClient
from src.retrieval.hybrid import HybridRetriever, RetrievalMode
from src.retrieval.vector_store import DEFAULT_LOCAL_PATH, QdrantVectorStore


def index_chunks(
    chunks: list[ArticleChunk],
    embedder: EmbeddingClient,
    vector_store: QdrantVectorStore,
    batch_size: int = 64,
) -> int:
    """Embed and upsert chunks into Qdrant in bounded batches."""
    total = 0
    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        vectors = embedder.embed_documents([chunk.text for chunk in batch])
        total += vector_store.upsert_chunks(batch, vectors)
    return total


def build_retriever(
    chunks: list[ArticleChunk],
    qdrant_url: str | None = None,
    qdrant_path: Path = DEFAULT_LOCAL_PATH,
) -> HybridRetriever:
    """Construct a HybridRetriever wired to local FastEmbed, Qdrant, and BM25."""
    embedder = EmbeddingClient()
    vector_store = QdrantVectorStore(url=qdrant_url, path=qdrant_path)
    bm25 = BM25Retriever(chunks)
    return HybridRetriever(embedder=embedder, vector_store=vector_store, bm25=bm25)


def main() -> None:
    """CLI entrypoint for indexing processed chunks and running retrieval queries."""
    parser = argparse.ArgumentParser(description="Index and query EU AI Act + GDPR chunks.")
    parser.add_argument(
        "--chunks",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Processed chunks JSON path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--qdrant-url",
        type=str,
        default=os.getenv("QDRANT_URL"),
        help="Optional Qdrant HTTP URL (e.g. http://localhost:6333).",
    )
    parser.add_argument(
        "--qdrant-path",
        type=Path,
        default=DEFAULT_LOCAL_PATH,
        help=(
            f"Local Qdrant storage path when --qdrant-url is unset (default: {DEFAULT_LOCAL_PATH})."
        ),
    )
    parser.add_argument("--index", action="store_true", help="Embed and upsert all chunks.")
    parser.add_argument("--query", type=str, default=None, help="Search query text.")
    parser.add_argument(
        "--mode",
        choices=["hybrid", "dense", "bm25"],
        default="hybrid",
        help="Retrieval mode (default: hybrid).",
    )
    parser.add_argument("--top-k", type=int, default=5, help="Number of results to return.")
    parser.add_argument(
        "--regulation",
        choices=[r.value for r in RegulationId],
        default=None,
        help="Optional regulation metadata filter.",
    )
    parser.add_argument(
        "--article",
        type=int,
        default=None,
        help="Optional article number metadata filter.",
    )
    args = parser.parse_args()

    chunks = load_chunks_json(args.chunks)
    retriever = build_retriever(
        chunks,
        qdrant_url=args.qdrant_url,
        qdrant_path=args.qdrant_path,
    )

    if args.index:
        indexed = index_chunks(chunks, retriever.embedder, retriever.vector_store)
        print(
            f"Indexed {indexed} chunks into Qdrant "
            f"(collection count: {retriever.vector_store.count()})"
        )

    if args.query:
        reg_filter = RegulationId(args.regulation) if args.regulation else None
        mode: RetrievalMode = args.mode
        results = retriever.search(
            args.query,
            top_k=args.top_k,
            mode=mode,
            regulation=reg_filter,
            article_number=args.article,
        )
        print(f"\n[{mode.upper()}] Query: {args.query!r}")
        for rank, res in enumerate(results, start=1):
            body_preview = res.chunk.text.split("\n", 1)[-1][:120]
            print(
                f"  {rank}. {res.chunk_id} | score={res.score:.4f} | "
                f"{res.chunk.article_title} | {body_preview!r}"
            )


if __name__ == "__main__":
    main()
