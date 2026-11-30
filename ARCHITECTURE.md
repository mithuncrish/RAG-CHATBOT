# Architecture Document

## 1. Purpose and Scope

This document describes the technical architecture for the **facts-only HDFC Mutual Fund FAQ assistant** defined in `PRD.md`. The system is a local-first Retrieval-Augmented Generation (RAG) prototype that answers narrow factual questions from five approved Groww pages, cites exactly one source link per factual answer, and exposes every pipeline stage for demonstration.

The architecture is driven by these PRD constraints:

- Fixed corpus of exactly five approved URLs; no link following.
- Explicit stored artifact at every stage: loading, normalization, chunking, embedding, vector indexing, retrieval, generation.
- Facts-only grounding with refusal of advice, prediction, comparison, portfolio questions, and PII-containing queries.
- Configuration in `config.yaml`; secrets and model selection in `.env`.
- Reproducible, rebuildable corpus with a build manifest.
- Lightweight UI (Streamlit or equivalent) with a pipeline inspector.

---

## 2. Architecture Overview

The system is a batch ingestion pipeline plus an online query pipeline, both sharing the same embedding configuration.

```text
                        INGESTION (batch / on demand)
Approved URLs (config.yaml)
        |
        v
[1] Loader ---------> data/raw_pages/            (HTML + fetch metadata)
        |
        v
[2] Normalizer -----> data/documents/            (clean text, headings, tables)
        |
        v
[3] Chunker --------> data/chunks/               (structured, traceable chunks)
        |
        v
[4] Embedder -------> data/embeddings/           (vectors + model metadata)
        |
        v
[5] Vector Store ---> data/chroma_db/ + data/build_manifest.json
                                     
                        QUERY (online)
User question
        |
        v
[A] Safety gate (PII + intent classification)
        |-- PII ----------> privacy rejection (no logging of raw query)
        |-- Advice -------> polite refusal + approved educational link
        |
        v
[B] Retriever ------> embed query (same model as [4])
        |              ChromaDB top-k + threshold + metadata filters
        |              data/retrieval_traces/  (redacted query, scores, chunks)
        |
        v
[C] Generator ------> LLM (Groq primary) with factual prompt
        |              validation: <=3 sentences, one citation, freshness line
        |              data/answer_traces/
        |
        v
[D] Streamlit UI ---> chat answer + pipeline inspector (stages 1-7)
```

**Key design decision:** every stage writes its output to disk before the next stage consumes it. This makes the demo inspectable and satisfies the PRD's transparency acceptance criteria (AC-3, AC-4, AC-14).

---

## 3. Component Design

### 3.1 Configuration & Secrets (`config.yaml`, `.env`)

**Responsibility:** single source of truth for all changeable settings; no secrets in code or config.

| Concern | Config location | Examples |
|---|---|---|
| Source URL list | `config.yaml` | Five approved Groww URLs |
| Artifact paths | `config.yaml` | `data/raw_pages`, `data/documents`, `data/chunks`, `data/embeddings`, `data/chroma_db`, traces |
| Chunking strategy & params | `config.yaml` | `heading_aware`, max chars/tokens, overlap |
| Embedding model & revision | `config.yaml` | `sentence-transformers/all-MiniLM-L6-v2` |
| Vector DB | `config.yaml` | type `chroma`, path, collection name |
| Retrieval | `config.yaml` | `top_k`, `min_similarity`, metadata filter fields |
| LLM provider & prompt version | `config.yaml` | provider `groq`, `prompt_template_version` |
| Secrets & model ID | `.env` | `GROQ_API_KEY`, `GROQ_MODEL` (default `qwen/qwen3.8-27b`), optional Gemini/OpenAI/Anthropic/Mistral keys |

**Rules:**
- Loader code must never hard-code a URL; it reads the allow-list from config.
- Ingestion and retrieval must load the *same* embedding config object to prevent model drift (FR-4, AC-6).
- `.env.example` documents all keys without real values; `.gitignore` excludes `.env` and `data/`.

### 3.2 Data Loader (`src/loader.py`)

**Responsibility:** fetch only the five approved URLs, persist raw responses, record provenance.

Behavior:
1. Read allow-listed URLs from `config.yaml`.
2. Perform HTTP GET with a descriptive `User-Agent`, timeout, and retry policy.
3. Do **not** parse or follow any links found in the page body (FR-2, AC-1).
4. Write one artifact per URL to `data/raw_pages/` containing:
   - `doc_id` (stable slug from URL)
   - `source_url`
   - `fetched_at` (ISO-8601 UTC)
   - `http_status`
   - `content_hash` (SHA-256 of raw HTML)
   - `page_title`
   - `raw_html`
   - `fetch_error` (null or message; failed pages are marked, not silently dropped)
5. Emit a fetch summary used later by the build manifest.

Failure handling: network errors, non-200 statuses, and anti-bot responses are recorded with `fetch_error`; the pipeline continues for other pages. A manual HTML fallback from an approved page is permitted by the PRD risk table.

### 3.3 Normalizer (`src/normalizer.py`)

**Responsibility:** convert raw HTML into clean, structured text while preserving document structure.

Behavior:
- Parse HTML (e.g., BeautifulSoup or equivalent).
- Remove scripts, styles, navigation, and boilerplate.
- Preserve headings (`h1`–`h6`) and tables — scheme facts such as expense ratio and exit load are frequently tabular (FR-2).
- Represent tables as Markdown-style or structured rows so numeric facts survive chunking.
- Write `data/documents/<doc_id>.json` with fields: `doc_id`, `source_url`, `fetched_at`, `title`, ordered `sections` (heading + text/table blocks).

### 3.4 Chunker (`src/chunker.py`)

**Responsibility:** split normalized documents into retrievable, source-traceable units.

Strategy (configurable): heading-aware chunking with size limits and overlap. Chunks are cut at section/table boundaries first; oversized sections fall back to token/character windows with configurable overlap.

Each chunk artifact (`data/chunks/chunks.jsonl`) contains:
- `chunk_id` (deterministic, e.g., `sha256(doc_id + chunk_index + text)[:12]`)
- `doc_id`, `chunk_index`, `text`
- `section_heading`
- `source_url`, `fetched_at`
- `chunking_strategy`
- `token_count` / `char_count`

Deterministic IDs enable reproducible rebuilds (NFR-4). Every chunk carries its source URL and section, satisfying AC-3.

### 3.5 Embedder (`src/embedder.py`)

**Responsibility:** convert chunks into vectors and store a separate embedding artifact.

Behavior:
- Load model from config (`sentence-transformers/all-MiniLM-L6-v2` by default).
- Record resolved model revision and vector dimension when available.
- Write `data/embeddings/embeddings.jsonl` with `chunk_id`, `embedding_model`, `model_revision`, `dimension`, and `vector`.
- Validate that embedding count equals chunk count (Phase 3 exit criteria).
- The same loader/config function is imported by the retriever to embed queries, guaranteeing identical preprocessing and model weights (FR-4, AC-6).

### 3.6 Vector Store (`src/vector_store.py`)

**Responsibility:** persist and rebuild the ChromaDB collection.

Behavior:
- Create or **clean rebuild** the configured collection (delete existing collection before ingest) so stale chunks never mix with new ones (FR-5, AC-5).
- Upsert chunk text, vectors, and all metadata (source URL, section, fetched_at, chunk index).
- Write `data/build_manifest.json` containing:
  - `source_urls`, `fetched_at` values, `content_hashes`
  - `chunking_config`, `embedding_model` (+ revision)
  - `collection_name`, `build_timestamp`
  - counts of documents/chunks/vectors
- Manifest allows operators to detect a stale index and trigger rebuild.

### 3.7 Safety Gate (`src/safety.py`)

**Responsibility:** pre- and post-processing guardrails before retrieval and after generation.

Pre-query checks:
- **PII detection/rejection:** regex + pattern rules for PAN, Aadhaar, account numbers, OTPs, emails, phone numbers. Matches produce a short privacy message and are *not* written to logs or traces (FR-9, AC-11). Only redacted forms may be logged.
- **Intent classification:** detect advisory, predictive, comparative-performance, and portfolio questions. Rule-based patterns first (fast, deterministic), optionally augmented by an LLM classifier. Matches produce a polite facts-only refusal with one approved educational link (FR-8, AC-10).

Post-generation validation:
- Answer grounded only in retrieved context.
- At most three sentences.
- Exactly one source link from the approved set.
- `Last updated from sources: <date>` line present.
- No computed returns, performance claims, or advice language.

If validation fails, the generator is retried with a stricter prompt or a safe fallback ("not found in approved sources") is returned.

### 3.8 Retriever (`src/retriever.py`)

**Responsibility:** find the best approved-source evidence for a safe query.

Behavior:
1. Embed the (already PII-checked) query with the ingestion embedding config.
2. Query ChromaDB for `top_k` candidates with `min_similarity` threshold.
3. Apply metadata filters when the query names a scheme/page (prefer exact scheme matches, e.g., filter by `doc_id` derived from scheme name) (FR-6).
4. Drop candidates below threshold; if none remain, return a "not found in approved sources" result.
5. Write `data/retrieval_traces/<trace_id>.json`: redacted query, candidate chunk IDs, similarity scores, selected chunks.

### 3.9 Generator (`src/generator.py`)

**Responsibility:** produce a concise, grounded, cited answer.

Behavior:
- Provider abstraction with Groq as primary; adapters for Gemini, OpenAI, Anthropic, Mistral selected via config/.env (FR-7).
- Prompt template is versioned in config (`prompt_template_version`) and stored with traces.
- Prompt rules: answer only from retrieved context; <=3 sentences; exactly one source link; freshness line; never invent facts; no advice/performance claims.
- When multiple chunks support the answer, choose one authoritative source URL for the single citation.
- Save `data/answer_traces/<trace_id>.json`: redacted query, selected chunk IDs, prompt version, model, raw and validated answer, citation URL, freshness date.

Answer format (from PRD):

```text
<1-3 factual sentences>

Source: <one approved URL>
Last updated from sources: <YYYY-MM-DD>
```

### 3.10 UI & Pipeline Inspector (`src/app.py`)

**Responsibility:** user-facing chat plus stage-by-stage demo view.

Required elements (FR-10):
- Welcome line and three example questions.
- Visible disclaimer: **"Facts-only. No investment advice."**
- Chat input and answer area; factual answers show one citation and freshness line.
- Pipeline inspector with seven views:
  1. Raw loaded pages (`data/raw_pages/`)
  2. Normalized documents (`data/documents/`)
  3. Chunks (`data/chunks/`)
  4. Embeddings preview (`data/embeddings/`, showing dimension and truncated vector)
  5. ChromaDB records + build manifest
  6. Retrieval results (latest trace)
  7. Final answer and citation (latest answer trace)

Implementation: Streamlit (or equivalent lightweight framework), local-first. A "Rebuild index" action triggers the batch pipeline and writes a fresh manifest. Query latency target: under 10 seconds excluding cold model download (NFR-5).

---

## 4. Data Flow & Artifact Contracts

| Stage | Input | Output artifact | Key fields |
|---|---|---|---|
| 1. Loading | Configured URLs | `data/raw_pages/<doc_id>.json` | doc_id, source_url, fetched_at, status, hash, title, raw_html |
| 2. Normalization | Raw page | `data/documents/<doc_id>.json` | doc_id, sections (heading, blocks) |
| 3. Chunking | Normalized doc | `data/chunks/chunks.jsonl` | chunk_id, index, text, heading, source_url, counts |
| 4. Embedding | Chunks | `data/embeddings/embeddings.jsonl` | chunk_id, model, revision, dimension, vector |
| 5. Indexing | Embeddings + chunks | `data/chroma_db/` + `data/build_manifest.json` | collection, manifest of sources/config |
| 6. Retrieval | Safe query | `data/retrieval_traces/<trace_id>.json` | redacted query, candidates, scores, selected |
| 7. Generation | Selected chunks | `data/answer_traces/<trace_id>.json` | answer, citation, freshness, prompt version |
| 8. UI | All artifacts | Rendered chat + inspector | — |

All timestamps are ISO-8601 UTC. `fetched_at` in the freshness line is derived from the selected chunk's source page fetch timestamp (date portion).

---

## 5. Module Layout

```text
project/
  config.yaml
  .env.example
  .gitignore
  README.md
  PRD.md
  ARCHITECTURE.md
  src/
    config.py          # loads config.yaml + .env, validates settings
    loader.py
    normalizer.py
    chunker.py
    embedder.py
    vector_store.py
    retriever.py
    generator.py
    safety.py
    pipeline.py        # orchestrates batch ingestion stages
    app.py             # Streamlit UI + inspector
  data/
    raw_pages/
    documents/
    chunks/
    embeddings/
    chroma_db/
    build_manifest.json
    retrieval_traces/
    answer_traces/
  docs/
    source_list.csv
    sample_qa.md
    disclaimer.md
```

---

## 6. Sequence Diagrams

### 6.1 Ingestion

```text
Operator/UI -> pipeline.py: start build
pipeline -> config.py: load sources, paths, chunking, embedding, DB
pipeline -> loader.py: fetch 5 URLs -> raw_pages/ + fetch summary
pipeline -> normalizer.py: raw -> documents/ (headings/tables preserved)
pipeline -> chunker.py: documents -> chunks.jsonl
pipeline -> embedder.py: chunks -> embeddings.jsonl (model + revision)
pipeline -> vector_store.py: clean rebuild collection, upsert, write manifest
pipeline -> UI: build complete, manifest available
```

### 6.2 Query

```text
User -> app.py: question
app -> safety.py: PII check -> reject with privacy message if matched
app -> safety.py: intent check -> refusal + approved link if advisory
app -> retriever.py: embed query -> ChromaDB search -> filtered traces
retriever -> app: selected chunks or "not found"
app -> generator.py: prompt with chunks -> LLM -> validate answer
generator -> app: answer + one citation + freshness line
app -> UI: display answer; inspector shows latest traces
```

---

## 7. Non-Functional Mapping

| Requirement | Architecture response |
|---|---|
| NFR-1 Accuracy | Retrieval-grounded generation; threshold + refusal when evidence weak; no computation of returns |
| NFR-2 Transparency | Artifact after every stage; one link + freshness line per answer |
| NFR-3 Safety | Safety gate (PII, advice) + post-generation validation |
| NFR-4 Reproducibility | Config-driven settings, deterministic chunk IDs, manifest, clean rebuild |
| NFR-5 Latency | Local embeddings, small corpus, top-k retrieval, rule-based guardrails before LLM call |
| NFR-6 Portability | Python + Streamlit + ChromaDB + `.env`; setup docs for Windows and macOS/Linux |

---

## 8. Acceptance Criteria Traceability

| AC | Supporting component |
|---|---|
| 1 (five URLs, no link following) | Loader + config allow-list |
| 2 (raw artifact metadata) | Loader artifact schema |
| 3 (traceable chunks) | Chunker fields |
| 4 (explicit embeddings) | Embedder artifact |
| 5 (configurable, rebuildable ChromaDB) | Vector store + manifest |
| 6 (same embedding model) | Shared config loader in embedder/retriever |
| 7 (one source link) | Generator prompt + validation |
| 8 (freshness line) | Generator + manifest/fetched_at |
| 9 (<=3 sentences) | Generator validation |
| 10 (refusals) | Safety gate |
| 11 (PII rejected, not logged raw) | Safety gate + redacted traces |
| 12 (no returns/advice) | Prompt rules + validation |
| 13 (disclaimer) | UI |
| 14 (stage outputs visible) | UI inspector + artifacts |
| 15 (clean setup) | README + `.env.example` + requirements |
| 16 (docs delivered) | `docs/` artifacts |

---

## 9. Key Decisions and Open Items

**Decisions:**
- Batch artifacts over streaming: required for demo transparency and reproducibility.
- Rule-based safety gate first: deterministic and fast; optional LLM classifier later.
- Clean rebuild rather than incremental upserts: prevents stale chunk mixing.
- One citation chosen from the selected chunks: enforced by prompt and post-validation.

**Open items from PRD Section 16 (must be resolved before final release):**
1. Confirm five URLs vs. 15–25 URL source list.
2. Confirm whether Groww-only sources are acceptable or AMC/SEBI/AMFI pages are required.
3. Verify the exact Groq model ID (`qwen/qwen3.8-27b`) against the provider's current list.
4. Choose the approved educational link used in advice refusals.
5. Decide hosting: app vs. notebook/demo video.

These do not block the local prototype architecture; each is isolated to config or documentation and can be changed without altering component boundaries.
