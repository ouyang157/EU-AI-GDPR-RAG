# Architecture Decision Records (DECISIONS.md)

This log documents the key technical decisions, trade-offs, and rejected alternatives behind the **EU AI-GDPR RAG** system.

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

## ADR-002: Structural Article-First Scope & Hierarchical Sub-Chunking Strategy
- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** DOM inspection of EUR-Lex HTMLs showed both regulations share the ELI structure (`div.eli-subdivision[id^="art_"]` under `cpt_*` chapters): EU AI Act has 113 articles (`min=223`, `median=1,925`, `p95=6,527`, `max=17,101` chars in `art_3` Definitions) plus 180 recitals and 13 annexes; GDPR has 99 articles (`min=223`, `median=1,404`, `p95=5,084`, `max=8,653` chars in `art_4` Definitions) plus 173 recitals and 0 annexes.
- **Decision:** In v1, ingest binding **Articles only** (212 articles total) and use **structural chunking with paragraph-level sub-chunking**: keep standard articles intact as a single chunk, and split oversized articles (e.g. `art_3`, `art_4`) along numbered paragraphs/definitions while injecting parent metadata (`Regulation | Chapter | Article`) into each sub-chunk. Defer recitals (`rct_*`) and annexes (`anx_*`) to v2.
- **Alternatives Considered:**
  - *Fixed-size token chunking (e.g. 500 tokens + overlap):* Rejected because it splits legal conditions/exceptions from their governing rule and strips article attribution.
  - *Whole-article mega-chunks without length cap:* Rejected because oversized articles like `art_3` (17,101 chars) risk silent truncation by embedding model context limits, suffer from semantic dilution (averaging dozens of distinct definitions into one blurry vector), and bloat LLM prompts.
- **Trade-offs / Consequences:** Preserves legal coherence, exact citation metadata, and high embedding precision; requires a dedicated DOM-aware parser and defers interpretive context from recitals/annexes until v2.

## ADR-003: Typed Ingestion Contracts & Deterministic Chunk IDs
- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** Without strict schemas and deterministic identifiers, re-running ingestion after parser or chunking fixes causes silent duplicate vectors in Qdrant, corrupts Top-K diversity, and lets unnormalized EUR-Lex whitespace (`\xa0`) leak into BM25 tokenization and embeddings.
- **Decision:** Define Pydantic v2 contracts in `src/ingestion/models.py` separating `ParsedArticle` (faithful DOM output) from `ArticleChunk` (atomic retrieval unit), enforce fail-fast validation with whitespace normalization (`normalize_legal_text`), auto-sync `char_count`, and use deterministic `chunk_id`s (e.g. `eu_ai_act:art_5`, `eu_ai_act:art_3:p_1`) for idempotent Qdrant upserts.
- **Alternatives Considered:**
  - *Plain Python dicts:* Rejected because missing/dirty fields fail late at indexing or prompt-time instead of ingestion-time.
  - *Random `uuid4()` point IDs:* Rejected because re-ingestion appends stale duplicate points instead of overwriting them, polluting retrieval and skewing Recall@K.
- **Trade-offs / Consequences:** Slightly stricter ingestion setup and requires mapping string `chunk_id`s to deterministic UUIDv5 (or integer IDs) when writing to Qdrant, in exchange for clean, idempotent pipelines.

## ADR-004: EUR-Lex Layout Table Extraction, Footnote Stripping & Chapter Breadcrumbs
- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** EUR-Lex XHTML represents numbered lists and definitions inside `art_*` using two-column `<table>` elements (55 articles in EU AI Act, 45 in GDPR), embeds inline footnote superscripts (`span.oj-note-tag` inside `<a>` tags, e.g. `(57)` in `art_78`, `(19)` in `gdpr art_4`) while footnote bodies live outside `div#art_*`, and nests sections inside chapters (`cpt_III > cpt_III.sct_1`).
- **Decision:** Extract direct child blocks of `div.eli-subdivision[id^="art_"]` using `get_text(" ", strip=True)` (space separator) + `normalize_legal_text()`, decompose inline `.oj-note-tag` anchor wrappers before extraction, preserve `Chapter > Section` breadcrumbs in `chapter_title`, and strip the stray trailing backtick in official AI Act `art_1`.
- **Alternatives Considered:**
  - *`get_text()` without separator:* Rejected because adjacent `<td>` cells concatenate (`"(1)‘AI system’"`), breaking word boundaries for BM25 and tokenizers.
  - *Keeping superscript footnote tags:* Rejected because orphan numeric markers like `(57)` without footnote body text pollute sentences and look like list markers.
- **Trade-offs / Consequences:** Loses inline cross-references to Official Journal footnote numbers in v1 (acceptable since footnote texts are out-of-scope OJ citations), in exchange for clean, word-boundary-safe paragraphs ready for structural chunking.

## ADR-005: CI-Safe Testing Strategy with Synthetic Fixtures & Local Corpus Checks
- **Date:** 2026-12-05
- **Status:** Accepted
- **Context:** Raw EUR-Lex HTML files (`data/raw/*.html`) are excluded from Git (ADR-001), so CI runners (e.g. GitHub Actions) clone the repo without local corpus files. Relying only on real-corpus tests would either fail in CI (`FileNotFoundError`) or skip everything silently (`SKIPPED` without testing parser logic).
- **Decision:** Pair fast, deterministic unit tests using `pytest` `tmp_path` synthetic HTML fixtures (replicating real edge cases like layout `<table>`, `.oj-note-tag`, `\xa0`, nested sections, and stray backticks) with full-corpus integration tests guarded by `@pytest.mark.skipif` when `data/raw/*.html` is absent.
- **Alternatives Considered:**
  - *Only real-corpus tests without `skipif`:* Rejected because CI fails whenever `data/raw/` is missing.
  - *Only `skipif` tests without synthetic fixtures:* Rejected because CI passes green while testing zero parser lines.
  - *Committing raw HTMLs to Git solely for tests:* Rejected to keep Git history lightweight and separated from reproducible external data.
- **Trade-offs / Consequences:** Requires keeping synthetic fixtures aligned with any newly discovered EUR-Lex DOM quirks, in exchange for millisecond CI feedback and full local corpus verification.

## ADR-006: 3-Level Hierarchical Chunking & Context Header Injection
- **Date:** 2026-12-06
- **Status:** Accepted
- **Context:** Clean parsed paragraphs showed a bimodal length distribution: median paragraph length is ~311–329 chars (~70 tokens), while giant single paragraphs reach 4,704 chars (`ai_act art_5[0]`) and 5,753 chars (`gdpr art_70[0]`). Furthermore, embedding models and BM25 only score chunk `text`, ignoring Qdrant payload metadata.
- **Decision:** Implement a 3-level chunker (`max_chars=2000` body budget) in `src/ingestion/chunker.py`: (1) keep articles `<= 2000` chars intact; (2) split oversized single paragraphs along lettered sub-points `(a)`, `(b)`... while preserving their introductory clause; (3) greedily pack consecutive blocks up to `max_chars`. Inject a contextual header `[Regulation | Chapter > Section | Article N - Title]` at the top of every chunk's `text` (**Context Injection**).
  - *Measured corpus output:* EU AI Act `113 articles -> 221 chunks` (`min=328`, `median=1,708`, `max=2,232` chars); GDPR `99 articles -> 161 chunks` (`min=293`, `median=1,519`, `max=2,221` chars); **382 chunks total**.
- **Alternatives Considered:**
  - *1 paragraph = 1 chunk without packing/splitting:* Rejected because ~300-char micro-chunks fragment legal context in Top-K while 4,700+ char paragraphs blur embeddings and risk token truncation.
  - *Storing hierarchy only in Qdrant payload metadata:* Rejected because embeddings and BM25 cannot see payload fields during similarity/lexical scoring, hurting recall on queries mentioning the regulation, chapter, or article title.
- **Trade-offs / Consequences:** Adds ~100–160 chars of repeated header overhead per chunk, in exchange for bounded chunk sizes, preserved legal clauses, and stronger hybrid retrieval recall.

## ADR-007: Local ONNX Embeddings (FastEmbed), Dual-Mode Qdrant & BM25 Retrieval Stack
- **Date:** 2026-12-06
- **Status:** Accepted
- **Context:** Phase 2 requires dense vector search, lexical search (BM25), and a vector database that mirrors production architecture while remaining zero-cost, privacy-friendly (EU legal/GDPR domain), and fast to test in CI.
- **Decision:**
  - *Embeddings:* Use `fastembed` with `BAAI/bge-small-en-v1.5` (384-dim ONNX Runtime on CPU).
  - *Vector DB:* Provide a container `compose.yml` for Qdrant (compatible with Podman/Docker, exposing HTTP/Dashboard on `6333` and gRPC on `6334`), while supporting local disk persistence (`qdrant_storage/`) as fallback and `:memory:` in unit tests.
  - *Lexical Search:* Use `rank-bm25` in pure Python so hybrid Reciprocal Rank Fusion (RRF) stays 100% transparent and inspectable.
- **Alternatives Considered:**
  - *Cloud embedding APIs (Gemini/OpenAI):* Rejected for default indexing to avoid API costs/rate limits during repeated `eval/` runs and to keep legal text local.
  - *PyTorch `sentence-transformers`:* Rejected due to heavy multi-GB dependencies when ONNX via `fastembed` runs faster on CPU for 382 chunks.
  - *Container-only Qdrant without local/in-memory fallback:* Rejected because CI and quick local unit tests should run without requiring a running container daemon.
- **Trade-offs / Consequences:** First local run downloads ~130 MB ONNX model weights (cached locally) and `BAAI/bge-small-en-v1.5` is English-focused (aligned with ADR-001), in exchange for zero-cost, reproducible, privacy-preserving retrieval.

## ADR-008: Deterministic UUIDv5 Point IDs, Cosine Similarity & Composable Payload Filters
- **Date:** 2026-12-06
- **Status:** Accepted
- **Context:** Qdrant only accepts unsigned integers or UUIDs as point IDs, requires a distance metric for vector indexing, and legal queries frequently target a specific regulation or article number.
- **Decision:** Map deterministic string `chunk_id`s to UUIDv5 (`uuid.uuid5(uuid.NAMESPACE_URL, chunk_id)`), configure collections with `Distance.COSINE`, use Qdrant 1.20+'s `query_points()` API, and build filters via a composable `conditions: list[FieldCondition]` list supporting optional `regulation` and `article_number` independently or together.
- **Alternatives Considered:**
  - *Euclidean distance (`Distance.EUCLID`):* Rejected because cosine measures vector angle (semantic direction) independently of magnitude and aligns with normalized BGE embeddings.
  - *Combined `if a and b` filter branching:* Rejected because passing only one filter silently skipped filtering; independent condition accumulation scales cleanly as new filters are added.
- **Trade-offs / Consequences:** Minor UUIDv5 hashing step on upsert, in exchange for idempotent re-indexing, accurate semantic ranking, and bug-free composable metadata filtering.

## ADR-009: Alphanumeric Legal BM25 & Reciprocal Rank Fusion (RRF, k=60)
- **Date:** 2026-12-06
- **Status:** Accepted
- **Context:** Dense semantic search (Qdrant cosine similarity in `[0, 1]`) captures conceptual intent but can miss exact legal identifiers (`Article 5`, `2024/1689`, `social scoring`), whereas BM25 (`rank-bm25`) excels at exact lexical matching but emits unbounded scores (e.g. `4.2`, `28.0`). Naively adding raw scores lets BM25 drown out dense scores, and min-max score normalization is brittle across varying query distributions.
- **Decision:** Pair an alphanumeric legal tokenizer (`[a-z0-9]+`, preserving article/regulation numbers) in `BM25Retriever` with **Reciprocal Rank Fusion (RRF)** in `src/retrieval/hybrid.py` using $\text{RRF}(d) = \sum_r \frac{1}{k + \text{rank}_r(d)}$ (`k=60`, over-fetching `top_k * 3` candidates per leg) and expose `mode="hybrid" | "dense" | "bm25"` for controlled ablation in `eval/`.
- **Alternatives Considered:**
  - *Raw score sum (`cosine + bm25`):* Rejected due to incompatible scales letting BM25 dominate dense similarity.
  - *Weighted min-max score normalization (`alpha * dense + (1 - alpha) * bm25`):* Rejected because query-dependent BM25 outliers distort normalized scores and require fragile hyperparameter tuning.
- **Trade-offs / Consequences:** RRF discards score-magnitude gaps between rank #1 and rank #2, in exchange for scale-invariant, parameter-free consensus boosting across dense and lexical retrievers.

## ADR-010: Defense-in-Depth Legal Generation (Structured Output, XML Delimiters & Citation Guardrails)
- **Date:** 2026-12-07
- **Status:** Accepted
- **Context:** LLMs are probabilistic and may still cite non-existent or unretrieved articles from pretraining memory or follow injected instructions despite strict system prompts. Additionally, Gemini free-tier daily rate limits are tight on standard Flash models (`20 RPD`), whereas Flash Lite models allow `500 RPD` / `15 RPM`.
- **Decision:** Implement **Defense in Depth** in `src/generation/`:
  1. Wrap retrieved chunks and user input in XML delimiters (`<context><excerpt chunk_id="...">`, `<question>`) to isolate untrusted data from `SYSTEM_PROMPT`.
  2. Enforce native Pydantic Structured Output (`CitedAnswer` with `citations` and `has_sufficient_evidence`) at `temperature=0.0`.
  3. Run deterministic post-LLM verification (`validate_citations`) in Python to catch 100% of hallucinated `chunk_id`s before trusting or displaying an answer.
  4. Configure the Gemini model via `.env` (`GEMINI_MODEL`, defaulting to a high-RPD Flash Lite model) behind a `GeneratorProtocol` interface so Ollama or another provider can be swapped without changing pipeline logic.
- **Alternatives Considered:**
  - *Prompt-only instructions without code validation:* Rejected because probabilistic instructions cannot guarantee 0% fabricated citations in a legal domain.
  - *Free-form markdown output parsed with regex:* Rejected as brittle compared to schema-enforced JSON Structured Output.
- **Trade-offs / Consequences:** Slightly higher schema/validation boilerplate and reliance on JSON-capable LLMs, in exchange for 100% deterministic hallucination detection on cited `chunk_id`s, reproducible `eval/` runs within free-tier quotas, and clean provider swappability.

## ADR-011: Decoupled RAG Evaluation (Article-Level Recall@K, MRR@K & Abstention)
- **Date:** 2026-12-07
- **Status:** Accepted
- **Context:** End-to-end RAG failures can stem from either retrieval (missing the right legal article) or generation (misreading context or fabricating citations). Additionally, comparing chunking sizes or retrieval modes requires deterministic, zero-cost retrieval metrics and reproducible `temperature=0.0` generation.
- **Decision:** Build a curated 18-case Golden Dataset (`eval/golden_dataset.json`: 8 EU AI Act, 6 GDPR, 2 cross-regulation, 2 out-of-scope) and evaluate Retrieval independently from Generation using article-level keys (`eu_ai_act:art_5`, invariant to chunk granularity) with **Recall@K** and **MRR@K** across `dense`, `bm25`, and `hybrid` modes, while tracking `invalid_citations` rate and out-of-scope abstention (`has_sufficient_evidence == False`) during generation evaluation.
- **Alternatives Considered:**
  - *Chunk-ID-level ground truth:* Rejected because changing `max_chars` alters sub-chunk indices (`:p_1` vs `:p_2`), invalidating the benchmark whenever chunking changes.
  - *LLM-as-a-judge only without retrieval metrics:* Rejected because it conflates retriever errors with generator errors and burns API quota on every retrieval tweak.
- **Trade-offs / Consequences:** Article-level recall does not distinguish sub-paragraphs within a long article like `art_3`, in exchange for stable, fast, zero-cost retrieval benchmarks across chunking and fusion experiments.











