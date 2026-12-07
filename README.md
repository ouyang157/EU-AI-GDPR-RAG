# EU AI-RGPD RAG

Zero-framework Retrieval-Augmented Generation (RAG) system built from scratch in **Python 3.12+** over two binding European Union regulations:
- **EU AI Act** — Regulation (EU) 2024/1689 (`113` articles → `221` chunks)
- **GDPR** — Regulation (EU) 2016/679 (`99` articles → `161` chunks)

Built without LangChain or LlamaIndex so every stage — HTML DOM parsing, hierarchical legal chunking, local ONNX embeddings, Qdrant indexing, BM25 tokenization, Reciprocal Rank Fusion, structured citations, and quantitative evaluation — is explicit, testable, and inspectable.

---

## Architecture

```mermaid
flowchart LR
    A["EUR-Lex HTMLs<br/>(AI Act + GDPR)"] --> B["parser.py<br/>(BeautifulSoup + lxml)"]
    B --> C["chunker.py<br/>(3-Level + Context Header)"]
    C --> D["chunks.json<br/>(382 ArticleChunks)"]
    D --> E["FastEmbed<br/>(BAAI/bge-small-en-v1.5)"]
    E --> F["Qdrant<br/>(Cosine + UUIDv5 + Filters)"]
    D --> G["BM25Okapi<br/>(Alphanumeric Tokenizer)"]
    F --> H["hybrid.py<br/>(RRF k=60, 3x Over-fetch)"]
    G --> H
    H --> I["GeminiGenerator<br/>(Structured Output, T=0.0)"]
    I --> J["validate_citations<br/>(Deterministic Audit)"]
```

---

## Key Engineering Highlights

Every architectural choice and trade-off is documented as an Architecture Decision Record in [`DECISIONS.md`](DECISIONS.md) (`ADR-001` through `ADR-011`):

1. **DOM-Aware Legal Ingestion (`src/ingestion/`):**
   - Handles EUR-Lex layout `<table>` lists, strips orphan superscript footnote markers (`.oj-note-tag`), preserves `Chapter > Section` breadcrumbs, and normalizes `\xa0` non-breaking spaces.
   - **3-Level Hierarchical Chunker (`max_chars=2000`):** Keeps standard articles intact, splits oversized paragraphs (`art_5[0]`, `art_70[0]`) along `(a)`, `(b)` sub-points while retaining the governing introductory clause, and packs short blocks greedily. Injects a contextual header (`[Regulation | Chapter | Article N - Title]`) into every chunk's `text` (**Context Injection**).
2. **Hybrid Retrieval (`src/retrieval/`):**
   - **Dense:** Local CPU ONNX embeddings via `fastembed` (`BAAI/bge-small-en-v1.5`, 384 dims) stored in Qdrant (`Distance.COSINE`) using deterministic `uuid5` point IDs for idempotent re-indexing and composable `regulation` + `article_number` payload filters. Supports containerized Qdrant (`compose.yml`) or zero-setup local disk persistence (`qdrant_storage/`).
   - **Lexical:** `BM25Okapi` with alphanumeric tokenization (`[a-z0-9]+`) to preserve legal identifiers (`2024/1689`, `Article 5`).
   - **Fusion:** Reciprocal Rank Fusion (`k=60`, `3x` candidate over-fetching) combining semantic and lexical rankings without brittle score normalization.
3. **Defense-in-Depth Generation (`src/generation/`):**
   - Wraps retrieved `<excerpt chunk_id="...">` blocks and `<question>` in XML boundary tags.
   - Enforces native Pydantic Structured Output (`CitedAnswer` with `citations` and `has_sufficient_evidence`) at `temperature=0.0`, with exponential backoff retries on transient `503`/`429` API errors.
   - Runs deterministic post-LLM verification (`validate_citations`) to flag 100% of hallucinated `chunk_id`s.

---

## Retrieval Benchmark (`eval/`)

Measured with `uv run python -m eval.run_eval` across the `16` in-domain cases of the `18`-case [`eval/golden_dataset.json`](eval/golden_dataset.json) (`8` EU AI Act, `6` GDPR, `2` cross-regulation, plus `2` out-of-scope abstention cases) over all `382` indexed chunks:

| Mode | Recall@3 | Recall@5 | MRR@5 | Avg Latency (ms) | Misses@5 |
| --- | ---: | ---: | ---: | ---: | --- |
| `dense` | 0.9062 | 0.9688 | 0.8698 | 14.67 | `cross_01` |
| `bm25` | 0.8438 | 0.8750 | 0.8021 | 10.34 | `ai_04`, `gdpr_01` |
| **`hybrid`** | 0.8750 | **1.0000** | **0.9187** | **16.89** | **None** |

**Takeaway:** Pure lexical search missed paraphrases (`"delete my personal information"` vs. `"erasure of personal data"` in `gdpr_01`), pure dense search missed multi-regulation fine comparison (`cross_01`) at `top_k=5`, and RRF hybrid retrieval achieved **100% Recall@5** and **0.9187 MRR@5** in **16.89 ms**.

---

## Quickstart

### 1. Install dependencies
```bash
uv sync --locked
```

### 2. Fetch official English EUR-Lex HTML texts
Save both official HTML documents into `data/raw/`:
- `data/raw/eu_ai_act_2024_1689.html` — `https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=OJ:L_202401689`
- `data/raw/gdpr_2016_679.html` — `https://eur-lex.europa.eu/legal-content/EN/TXT/HTML/?uri=CELEX:32016R0679`

### 3. Ingest and index
```bash
# Parse HTMLs and build data/processed/chunks.json (382 chunks)
uv run python -m src.ingestion.pipeline

# Optional: start containerized Qdrant UI (http://localhost:6333/dashboard)
# podman compose up -d   (or: docker compose up -d)

# Embed and upsert all chunks into Qdrant
uv run python -m src.retrieval.index --index
```

### 4. Query retrieval or full RAG with citations
```bash
# Retrieval-only search (no LLM API key required)
uv run python -m src.retrieval.index --query "Can I ask a company to delete my personal information?" --mode hybrid

# Full RAG with Gemini Structured Output citations
cp .env.example .env   # add your GEMINI_API_KEY
uv run python -m src.generation.generator --query "Is social scoring prohibited under the EU AI Act?"
```

### 5. Run evaluation & tests
```bash
uv run python -m eval.run_eval                   # zero-cost retrieval benchmark
uv run python -m eval.run_eval --with-generation # includes Gemini citation & abstention audit
uv run pytest -v
uv run ruff check .
```

---

## Project Layout

```text
├── .github/workflows/ci.yml   # GitHub Actions: ruff lint/format + pytest
├── compose.yml                # Qdrant container service (Podman / Docker)
├── DECISIONS.md               # Architecture Decision Records (ADR-001 .. ADR-011)
├── pyproject.toml             # uv, ruff, and pytest configuration
├── src/
│   ├── ingestion/             # models.py, parser.py, chunker.py, pipeline.py
│   ├── retrieval/             # embeddings.py, vector_store.py, bm25.py, hybrid.py, index.py
│   └── generation/            # prompts.py, generator.py
├── eval/                      # golden_dataset.json, metrics.py, run_eval.py
└── tests/                     # CI-safe offline unit tests + local corpus integration tests
```

---

## v1 Limitations & v2 Roadmap
- **Scope:** v1 indexes binding Articles only (`212` articles); EU AI Act Annexes (e.g., Annex III high-risk use cases) and Recitals (`rct_*`) are deferred to v2.
- **Scale:** In-memory `BM25Okapi` is fast for `382` chunks; multi-million-chunk corpora should migrate lexical search to Qdrant native sparse vectors.
- **Language & Precision:** `BAAI/bge-small-en-v1.5` targets English queries; multilingual EU queries can swap in `BAAI/bge-m3` plus an optional cross-encoder reranker before generation.
