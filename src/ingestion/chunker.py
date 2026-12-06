"""Hierarchical structural chunker for parsed EUR-Lex legal articles."""

import re

from src.ingestion.models import REGULATION_METADATA, ArticleChunk, ParsedArticle

# Matches lettered legal list items like '(a) ', '(b) ', ..., '(aa) ' inside a paragraph.
_SUBPOINT_SPLIT_RE = re.compile(r"(?=\([a-z]{1,2}\)\s)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.;])\s+")


def _build_context_header(article: ParsedArticle) -> str:
    """Build a contextual prefix injected into every chunk for retrieval and citation clarity."""
    reg_name = REGULATION_METADATA[article.regulation]["display_name"]
    parts = [reg_name]
    if article.chapter_title:
        parts.append(article.chapter_title)
    parts.append(f"Article {article.article_number} - {article.article_title}")
    return f"[{' | '.join(parts)}]"


def _make_chunk(
    article: ParsedArticle,
    body: str,
    chunk_id: str,
    paragraph_ref: str | None = None,
) -> ArticleChunk:
    """Wrap a chunk body with its contextual header and return a validated ArticleChunk."""
    header = _build_context_header(article)
    return ArticleChunk(
        chunk_id=chunk_id,
        regulation=article.regulation,
        celex_id=article.celex_id,
        chapter_id=article.chapter_id,
        chapter_title=article.chapter_title,
        article_number=article.article_number,
        article_title=article.article_title,
        paragraph_ref=paragraph_ref,
        text=f"{header}\n{body}",
    )


def _split_by_sentences(text: str, max_chars: int) -> list[str]:
    """Fallback splitter along sentence boundaries when a single sub-point exceeds max_chars."""
    sentences = _SENTENCE_SPLIT_RE.split(text)
    pieces: list[str] = []
    current = ""
    for sentence in sentences:
        if not current:
            current = sentence
        elif len(current) + 1 + len(sentence) <= max_chars:
            current = f"{current} {sentence}"
        else:
            pieces.append(current)
            current = sentence
    if current:
        pieces.append(current)
    return pieces


def _split_oversized_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Split a single paragraph > max_chars along lettered sub-points '(a)', '(b)'...

    Preserves the introductory clause (e.g. '1. The following AI practices shall be prohibited:')
    on each sub-block so every resulting chunk keeps its governing legal rule.
    """
    parts = [p.strip() for p in _SUBPOINT_SPLIT_RE.split(paragraph) if p.strip()]
    if len(parts) <= 1:
        return _split_by_sentences(paragraph, max_chars)

    # If the first fragment does not start with '(a)', treat it as the shared intro clause.
    intro = ""
    if not parts[0].startswith("("):
        intro = parts[0]
        subpoints = parts[1:]
    else:
        subpoints = parts

    # Cap intro length so it never consumes the whole budget of a sub-chunk.
    prefix = f"{intro} " if intro and len(intro) < max_chars // 2 else ""
    budget = max_chars - len(prefix)

    blocks: list[str] = []
    for sp in subpoints:
        if len(sp) <= budget:
            blocks.append(f"{prefix}{sp}")
        else:
            for piece in _split_by_sentences(sp, budget):
                blocks.append(f"{prefix}{piece}")
    return blocks


def _pack_blocks(blocks: list[str], max_chars: int) -> list[str]:
    """Greedily pack consecutive blocks into groups up to max_chars (joined by '\\n')."""
    packed: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        if not current:
            current.append(block)
            current_len = len(block)
        else:
            if current_len + 1 + len(block) <= max_chars:
                current.append(block)
                current_len += 1 + len(block)
            else:
                packed.append("\n".join(current))
                current = [block]
                current_len = len(block)
    if current:
        packed.append("\n".join(current))
    return packed


def chunk_article(article: ParsedArticle, max_chars: int = 2000) -> list[ArticleChunk]:
    """Split a single ParsedArticle into 1 or more contextualized ArticleChunks."""
    if len(article.full_text) <= max_chars:
        return [
            _make_chunk(
                article,
                article.full_text,
                f"{article.regulation.value}:art_{article.article_number}",
                None,
            )
        ]
    blocks: list[str] = []
    for p in article.paragraphs:
        if len(p) > max_chars:
            blocks.extend(_split_oversized_paragraph(p, max_chars))
        else:
            blocks.append(p)
    grouped_bodies = _pack_blocks(blocks, max_chars)
    chunks: list[ArticleChunk] = []
    for idx, body in enumerate(grouped_bodies, start=1):
        chunks.append(
            _make_chunk(
                article,
                body,
                f"{article.regulation.value}:art_{article.article_number}:p_{idx}",
                f"part_{idx}",
            )
        )
    return chunks


def chunk_articles(articles: list[ParsedArticle], max_chars: int = 2000) -> list[ArticleChunk]:
    """Chunk a list of parsed articles while preserving deterministic order."""
    chunks: list[ArticleChunk] = []
    for article in articles:
        chunks.extend(chunk_article(article, max_chars=max_chars))
    return chunks
