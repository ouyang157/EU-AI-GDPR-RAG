"""HTML parser for EUR-Lex Regulation documents (EU AI Act & GDPR)."""

import re
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, Tag, XMLParsedAsHTMLWarning

from src.ingestion.models import (
    REGULATION_METADATA,
    ParsedArticle,
    RegulationId,
    normalize_legal_text,
)

_ARTICLE_NUM_RE = re.compile(r"\bArticle\s+(\d+)\b")
_SPACE_BEFORE_PUNCT_RE = re.compile(r" +([.,;:])")


def _strip_footnote_refs(article_el: Tag) -> None:
    """Remove inline EUR-Lex footnote markers like '(57)' before text extraction."""
    # Footnote bodies live outside div#art_*; keeping only the superscript '(57)'
    # inside sentences creates false numeric tokens in BM25 and confuses list markers.
    for note_tag in article_el.select(".oj-note-tag"):
        parent = note_tag.parent
        if parent is not None and parent.name == "a":
            parent.decompose()
        else:
            note_tag.decompose()
    # Merge adjacent text nodes left by decompose() so get_text(" ") does not
    # insert stray spaces before punctuation like '.' or ';'.
    article_el.smooth()


def _extract_chapter_context(article_el: Tag) -> tuple[str | None, str | None]:
    """Build innermost chapter/section ID and human-readable hierarchy breadcrumb."""
    ancestors: list[Tag] = []
    for parent in article_el.parents:
        if parent.name != "div":
            continue
        parent_id = parent.get("id") or ""
        if parent_id.startswith("cpt_") and ".tit_" not in parent_id:
            ancestors.append(parent)

    if not ancestors:
        return None, None

    # BeautifulSoup yields parents inner-to-outer; reverse for Chapter -> Section order.
    ancestors.reverse()
    innermost_id = ancestors[-1].get("id")

    parts: list[str] = []
    for node in ancestors:
        label_el = node.select_one(":scope > p.oj-ti-section-1")
        title_el = node.select_one(":scope > div.eli-title")
        label = normalize_legal_text(label_el.get_text(" ", strip=True)) if label_el else ""
        title = normalize_legal_text(title_el.get_text(" ", strip=True)) if title_el else ""
        segment = " - ".join(item for item in (label, title) if item)
        if segment:
            parts.append(segment)

    breadcrumb = " > ".join(parts) if parts else None
    return innermost_id, breadcrumb


def _extract_article_number(article_el: Tag, article_id: str) -> int:
    """Parse integer article number from header text, falling back to ELI element ID."""
    header_el = article_el.select_one(":scope > p.oj-ti-art")
    if header_el is not None:
        header_text = normalize_legal_text(header_el.get_text(" ", strip=True))
        match = _ARTICLE_NUM_RE.search(header_text)
        if match:
            return int(match.group(1))

    if article_id.startswith("art_") and article_id[4:].isdigit():
        return int(article_id[4:])
    raise ValueError(f"Unable to parse article number for element id={article_id!r}")


def _extract_article_title(article_el: Tag, article_id: str) -> str:
    """Extract and clean the article subtitle (e.g. 'Definitions')."""
    subtitle_el = article_el.select_one("p.oj-sti-art")
    if subtitle_el is None:
        raise ValueError(f"Missing article subtitle (p.oj-sti-art) for id={article_id!r}")

    # Strip stray trailing backtick present in the official EUR-Lex HTML for AI Act art_1.
    title = normalize_legal_text(subtitle_el.get_text(" ", strip=True)).rstrip("`").strip()
    if not title:
        raise ValueError(f"Empty article subtitle for id={article_id!r}")
    return title


def _extract_paragraphs(article_el: Tag) -> list[str]:
    """Extract top-level paragraph and layout-table blocks from an article element."""
    paragraphs: list[str] = []
    for child in article_el.find_all(recursive=False):
        if not isinstance(child, Tag):
            continue
        classes = child.get("class") or []
        if child.name == "p" and "oj-ti-art" in classes:
            continue
        if child.name == "div" and "eli-title" in classes:
            continue

        # Pass " " separator so two-column EUR-Lex layout <table> cells don't glue together.
        text = normalize_legal_text(child.get_text(" ", strip=True))
        # Removing inline footnote anchors leaves EUR-Lex's preceding \xa0 before ';' or '.'.
        text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
        if text:
            paragraphs.append(text)
    return paragraphs


def parse_regulation_html(html_path: Path, regulation: RegulationId) -> list[ParsedArticle]:
    """Parse a EUR-Lex regulation HTML file into a list of validated ParsedArticle objects."""
    if not html_path.is_file():
        raise FileNotFoundError(f"Regulation HTML not found: {html_path}")

    html = html_path.read_text(encoding="utf-8")
    # EUR-Lex serves XHTML with an XML declaration; using the lxml HTML parser with the
    # warning suppressed tolerates HTML entities cleanly while remaining fast on multi-MB files.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", XMLParsedAsHTMLWarning)
        soup = BeautifulSoup(html, "lxml")

    celex_id = REGULATION_METADATA[regulation]["celex_id"]
    article_divs = [
        el for el in soup.select("div.eli-subdivision") if (el.get("id") or "").startswith("art_")
    ]
    if not article_divs:
        raise ValueError(f"No article elements (div.eli-subdivision[id^='art_']) in {html_path}")

    parsed: list[ParsedArticle] = []
    for article_el in article_divs:
        article_id = article_el.get("id", "")
        _strip_footnote_refs(article_el)
        chapter_id, chapter_title = _extract_chapter_context(article_el)
        article_number = _extract_article_number(article_el, article_id)
        article_title = _extract_article_title(article_el, article_id)
        paragraphs = _extract_paragraphs(article_el)

        parsed.append(
            ParsedArticle(
                regulation=regulation,
                celex_id=celex_id,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                article_number=article_number,
                article_title=article_title,
                paragraphs=paragraphs,
            )
        )

    return parsed
