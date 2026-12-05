"""Typed data contracts for the legal document ingestion pipeline."""

import re
from enum import StrEnum

from pydantic import BaseModel, Field, field_validator, model_validator

_HORIZONTAL_WS_RE = re.compile(r"[^\S\n]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


class RegulationId(StrEnum):
    """Canonical identifiers for the supported EU legal corpora."""

    EU_AI_ACT = "eu_ai_act"
    GDPR = "gdpr"


REGULATION_METADATA: dict[RegulationId, dict[str, str]] = {
    RegulationId.EU_AI_ACT: {
        "celex_id": "32024R1689",
        "display_name": "Regulation (EU) 2024/1689 (EU AI Act)",
    },
    RegulationId.GDPR: {
        "celex_id": "32016R0679",
        "display_name": "Regulation (EU) 2016/679 (GDPR)",
    },
}


def normalize_legal_text(text: str) -> str:
    """Normalize EUR-Lex whitespace (e.g. non-breaking spaces) while preserving line breaks."""
    # EUR-Lex XHTML heavily uses \xa0 between 'Article' and its number or list markers;
    # normalizing prevents tokenization mismatches in BM25 and duplicate embeddings.
    cleaned = text.replace("\xa0", " ").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _HORIZONTAL_WS_RE.sub(" ", cleaned)
    cleaned = "\n".join(line.strip() for line in cleaned.split("\n"))
    cleaned = _MULTI_NEWLINE_RE.sub("\n\n", cleaned)
    return cleaned.strip()


def _require_non_empty(value: str, field_name: str) -> str:
    normalized = normalize_legal_text(value)
    if not normalized:
        raise ValueError(f"{field_name} must not be empty after normalization")
    return normalized


class ParsedArticle(BaseModel):
    """Structured representation of a single legal article extracted from EUR-Lex HTML."""

    regulation: RegulationId
    celex_id: str
    chapter_id: str | None = None
    chapter_title: str | None = None
    article_number: int = Field(ge=1)
    article_title: str
    paragraphs: list[str] = Field(min_length=1)

    @field_validator("celex_id", "article_title")
    @classmethod
    def _validate_required_text(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)

    @field_validator("chapter_id", "chapter_title")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = normalize_legal_text(value)
        return normalized or None

    @field_validator("paragraphs")
    @classmethod
    def _validate_paragraphs(cls, paragraphs: list[str]) -> list[str]:
        cleaned = [normalize_legal_text(p) for p in paragraphs]
        cleaned = [p for p in cleaned if p]
        if not cleaned:
            raise ValueError("paragraphs must contain at least one non-empty paragraph")
        return cleaned

    @property
    def full_text(self) -> str:
        """Return all article paragraphs joined cleanly for size inspection or single-chunk use."""
        return "\n".join(self.paragraphs)


class ArticleChunk(BaseModel):
    """Atomic retrieval unit persisted to JSON and indexed into vector/lexical stores."""

    # Deterministic IDs (e.g. 'eu_ai_act:art_5' or 'eu_ai_act:art_3:p_1') make
    # Qdrant upserts idempotent across re-ingestion runs.
    chunk_id: str
    regulation: RegulationId
    celex_id: str
    chapter_id: str | None = None
    chapter_title: str | None = None
    article_number: int = Field(ge=1)
    article_title: str
    paragraph_ref: str | None = None
    text: str
    char_count: int = Field(default=0, ge=0)

    @field_validator("chunk_id", "celex_id", "article_title", "text")
    @classmethod
    def _validate_required_text(cls, value: str, info) -> str:
        return _require_non_empty(value, info.field_name)

    @field_validator("chapter_id", "chapter_title", "paragraph_ref")
    @classmethod
    def _normalize_optional_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        normalized = normalize_legal_text(value)
        return normalized or None

    @model_validator(mode="after")
    def _sync_char_count(self) -> "ArticleChunk":
        # Derive char_count from the normalized text so callers cannot introduce drift.
        self.char_count = len(self.text)
        return self
