"""End-to-end ingestion CLI pipeline: EUR-Lex HTML -> ParsedArticle -> ArticleChunk JSON."""

import argparse
import json
from collections import Counter
from pathlib import Path

from src.ingestion.chunker import chunk_articles
from src.ingestion.models import ArticleChunk, RegulationId
from src.ingestion.parser import parse_regulation_html

DEFAULT_SOURCES: dict[RegulationId, Path] = {
    RegulationId.EU_AI_ACT: Path("data/raw/eu_ai_act_2024_1689.html"),
    RegulationId.GDPR: Path("data/raw/gdpr_2016_679.html"),
}
DEFAULT_OUTPUT_PATH = Path("data/processed/chunks.json")


def save_chunks_json(chunks: list[ArticleChunk], output_path: Path) -> None:
    """Serialize validated ArticleChunks to formatted UTF-8 JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [chunk.model_dump(mode="json") for chunk in chunks]
    # Preserve Unicode legal quotation marks (e.g. ‘AI system’) instead of \uXXXX escapes
    # so the processed JSON remains directly readable during manual debugging.
    output_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def load_chunks_json(input_path: Path) -> list[ArticleChunk]:
    """Load and validate ArticleChunks from a processed JSON file."""
    raw = json.loads(input_path.read_text(encoding="utf-8"))
    return [ArticleChunk.model_validate(item) for item in raw]


def run_ingestion(
    sources: dict[RegulationId, Path],
    output_path: Path,
    max_chars: int = 2000,
) -> list[ArticleChunk]:
    """Parse and chunk all configured regulations, then persist the chunks to JSON."""
    all_chunks: list[ArticleChunk] = []
    for regulation, html_path in sources.items():
        articles = parse_regulation_html(html_path, regulation)
        chunks = chunk_articles(articles, max_chars)
        all_chunks.extend(chunks)
    save_chunks_json(all_chunks, output_path)
    return all_chunks


def main() -> None:
    """CLI entrypoint for running the local ingestion pipeline."""
    parser = argparse.ArgumentParser(
        description="Ingest EUR-Lex HTML regulations into JSON chunks."
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=2000,
        help="Target maximum body size in characters per chunk (default: 2000).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Output JSON file path (default: {DEFAULT_OUTPUT_PATH}).",
    )
    args = parser.parse_args()

    chunks = run_ingestion(DEFAULT_SOURCES, output_path=args.output, max_chars=args.max_chars)
    counts = Counter(chunk.regulation.value for chunk in chunks)
    print(f"Saved {len(chunks)} chunks to {args.output} ({dict(counts)})")


if __name__ == "__main__":
    main()
