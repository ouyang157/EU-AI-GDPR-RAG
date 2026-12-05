# Architecture Decision Records (DECISIONS.md)

This log documents the key technical decisions, trade-offs, and rejected alternatives behind the **EU AI-RGPD RAG** system.

<!--
Template for each entry:

## ADR-NNN: Short Decision Title
- **Date:** YYYY-MM-DD
- **Status:** Accepted | Superseded
- **Context:** What problem or constraint forced this decision?
- **Decision:** What did we choose to do?
- **Alternatives Considered:** What else could we have used, and why did we reject it?
- **Trade-offs / Consequences:** What did we gain and what cost/complexity did we accept?
-->

## ADR-001: Zero-Framework Architecture & English Legal Corpus
- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** Building a production-grade RAG over the EU AI Act (Regulation 2024/1689) and GDPR (Regulation 2016/679) to master every retrieval and generation step without hidden abstractions.
- **Decision:** Use pure Python 3.12+ with `uv` (`uv.lock` tracked), `pydantic`, `beautifulsoup4` + `lxml`, `ruff` + `pytest`, and ingest the official English (`EN`) EUR-Lex HTML texts. Exclude raw/processed data artifacts from Git.
- **Alternatives Considered:** LangChain/LlamaIndex (rejected: hides chunking, hybrid fusion, and prompt logic behind opaque wrappers); standard `html.parser` (rejected: slower on multi-MB legal HTML); Spanish corpus (rejected: English aligns better with technical interviews and standard LLM benchmarks).
- **Trade-offs / Consequences:** More explicit plumbing code to write and maintain ourselves, and contributors must fetch/build local data rather than pulling pre-chunked files from Git.

