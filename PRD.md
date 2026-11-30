# Product Requirements Document (PRD)

## 1. Product Overview

Build a small **facts-only FAQ assistant** for HDFC Mutual Fund schemes using Retrieval-Augmented Generation (RAG). The assistant answers narrow factual questions from a fixed set of public Groww pages and cites exactly one source link in every answer. It must **not** provide investment advice, performance comparisons, return calculations, or opinions.

This project is primarily a **RAG demonstration**: every pipeline stage (loading, chunking, embedding, vector storage, retrieval, and generation) must store its output explicitly so it can be shown in the prototype.

---

## 2. Problem Statement

Retail users and support/content teams repeatedly ask basic mutual-fund facts such as expense ratio, exit load, minimum SIP, ELSS lock-in, riskometer, benchmark, and how to download statements. Manually finding these facts is slow and error-prone.

A RAG assistant can answer these questions concisely from a small, controlled corpus. The main challenge is not broad knowledge, but **grounding**: the assistant must only use the approved sources, cite them, refuse advice questions, and expose the pipeline stages for demonstration.

---

## 3. Goals

1. Answer factual questions about the in-scope AMC page and four HDFC schemes.
2. Provide exactly one clear citation link in every factual answer.
3. Refuse opinionated, advisory, or portfolio questions politely.
4. Keep every answer to **three sentences or fewer**.
5. Add a source freshness line: `Last updated from sources: <date>`.
6. Store and display intermediate outputs for each RAG stage.
7. Keep embedding model, vector DB, chunking strategy, and LLM settings in a config file.
8. Keep API keys and model selection secrets in `.env`.
9. Avoid PII, performance claims, and unsupported facts.

---

## 4. Non-Goals

- No investment advice, recommendations, or “should I buy/sell?” answers.
- No return calculation, comparison, ranking, or performance claims.
- No scraping of internal links from the approved pages.
- No use of private app screens, logged-in content, or third-party blogs as sources.
- No storage of PAN, Aadhaar, account numbers, OTPs, emails, phone numbers, or other PII.
- No broad mutual-fund coverage beyond the configured source set.

---

## 5. Target Users

- **Retail users** comparing basic scheme facts.
- **Support/content teams** answering repetitive mutual-fund FAQ questions.
- **Demo audience** evaluating the RAG pipeline stages and citation quality.

---

## 6. Source Scope

### 6.1 Approved source pages

The scraper may fetch **only** the following five pages. It must not follow links found inside them.

| # | Page | URL |
|---|---|---|
| 1 | AMC overview — HDFC Mutual Fund | `https://groww.in/mutual-funds/amc/hdfc-mutual-funds` |
| 2 | Large Cap — HDFC Large Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-large-cap-fund-direct-growth` |
| 3 | Flexi Cap — HDFC Flexi Cap Direct Plan Growth | `https://groww.in/mutual-funds/hdfc-equity-fund-direct-growth` |
| 4 | ELSS — HDFC ELSS Tax Saver Fund Direct Plan Growth | `https://groww.in/mutual-funds/hdfc-elss-tax-saver-fund-direct-plan-growth` |
| 5 | Mid Cap — HDFC Mid Cap Fund Direct Growth | `https://groww.in/mutual-funds/hdfc-mid-cap-fund-direct-growth` |

### 6.2 Sourcing assumption

For this exercise, the five Groww URLs above are treated as the approved public source set. The statement also mentions “AMC/SEBI/AMFI pages” and a “source list of 15–25 URLs”, which conflicts with the instruction to scrape only these five pages.

**Assumption:** scrape only the five configured pages. Additional URLs may be added only after explicit approval and config update. See Open Questions.

---

## 7. Supported Query Types

The assistant should answer factual queries such as:

- “What is the expense ratio of HDFC Large Cap Fund Direct Growth?”
- “What is the exit load for HDFC Flexi Cap Direct Plan Growth?”
- “What is the minimum SIP for HDFC Mid Cap Fund Direct Growth?”
- “What is the lock-in period for HDFC ELSS Tax Saver Fund?”
- “What is the riskometer/risk level for this scheme?”
- “What is the benchmark of HDFC Large Cap Fund Direct Growth?”
- “How do I download a capital-gains statement?”

The assistant should refuse or safely redirect queries such as:

- “Should I buy this fund?”
- “Which fund is best?”
- “Will this fund give good returns?”
- “Compare returns between these funds.”
- “Build a portfolio for me.”
- Any query containing PAN, Aadhaar, account number, OTP, email, or phone number.

---

## 8. Functional Requirements

### FR-1: Configuration-driven pipeline

- All changeable pipeline settings must live in a config file, for example `config.yaml`.
- Settings must include:
  - Source URL list.
  - Raw/normalized/chunk/embedding/vector output paths.
  - Chunking strategy and parameters.
  - Embedding model name and revision.
  - Vector DB type, path, and collection name.
  - Retrieval settings such as top-k and minimum similarity score.
  - LLM provider and model name.
  - Prompt template version.
- Secrets must come from `.env`:
  - Groq API key and model name.
  - Optional keys for Gemini, OpenAI, Anthropic, and Mistral.
- No API key or secret may be hard-coded.

### FR-2: Data loading

- Fetch only the five approved URLs.
- Do not scrape internal links.
- Store raw HTML and fetch metadata.
- Record `fetched_at`, `source_url`, HTTP status, content hash, and page title.
- Skip or clearly mark failed pages.
- Preserve tables and headings during text extraction because scheme facts are often tabular.

### FR-3: Data chunking

- Chunk based on document structure where possible: headings, sections, and tables.
- Use a configurable strategy, such as heading-aware chunking with token/character limits and overlap.
- Store each chunk with:
  - `chunk_id`
  - `doc_id`
  - `chunk_index`
  - `text`
  - `section_heading`
  - `source_url`
  - `fetched_at`
  - `chunking_strategy`
  - token or character count
- Chunks must remain traceable to their source page.

### FR-4: Data embedding

- Use `sentence-transformers/all-MiniLM-L6-v2` by default.
- Model name must be configurable.
- Store embeddings in a separate stage output with:
  - `chunk_id`
  - embedding model name
  - model revision if available
  - vector dimension
  - vector values
- Use the **same embedding configuration** for ingestion and retrieval.

### FR-5: Vector database

- Use ChromaDB for this exercise.
- Vector DB path and collection name must be configurable.
- Persist ingested vectors and metadata.
- Store a build manifest containing:
  - Source URLs
  - Fetch timestamps
  - Content hashes
  - Chunking config
  - Embedding model
  - Collection name
  - Build timestamp
- Support a clean rebuild so stale chunks are not mixed with new ones.

### FR-6: Retrieval

- Embed the user query using the same embedding model used for ingestion.
- Retrieve top-k chunks from ChromaDB.
- Use only chunks above a configurable similarity threshold.
- Prefer exact scheme/page matches using metadata filters where possible.
- Store retrieval details for demo:
  - Query, with PII redacted or rejected before logging.
  - Candidate chunk IDs.
  - Similarity scores.
  - Selected chunks.
- If no relevant evidence is found, respond with a facts-only “not found in approved sources” message.

### FR-7: Answer generation

- Use Groq as the primary LLM provider.
- Default model: `qwen/qwen3.8-27b`, read from `.env`.
- Support configurable alternative providers: Gemini, OpenAI, Anthropic, and Mistral.
- Prompt rules:
  - Answer only from retrieved context.
  - Be factual and concise.
  - Maximum three sentences.
  - Include exactly one source link.
  - Add `Last updated from sources: <date>`.
  - Never invent facts.
  - Never provide advice or performance claims.
- If multiple chunks support the answer, still show exactly one citation link.

### FR-8: Advice refusal and safe redirect

- Detect advisory, predictive, comparative-performance, and portfolio questions.
- Respond politely with a facts-only refusal.
- Include a relevant educational link from the approved/configured source set.
- Example refusal tone:  
  “I can only provide factual information from the approved sources and cannot recommend whether to buy or sell. You can review scheme facts on the HDFC Mutual Fund AMC overview page: <link>.”

### FR-9: PII protection

- Do not accept or store PAN, Aadhaar, account numbers, OTPs, emails, or phone numbers.
- Reject queries containing likely PII with a short privacy message.
- Redact sensitive patterns before writing query logs or retrieval traces.
- Do not place PII in prompts sent to the LLM.

### FR-10: UI requirements

The UI must include:

- A welcome line, for example:  
  “Ask factual questions about the configured HDFC mutual fund pages.”
- Three example questions.
- A visible disclaimer note:  
  **“Facts-only. No investment advice.”**
- A chat input and answer area.
- One citation link in every factual answer.
- A source freshness line in every factual answer.
- A pipeline inspector view showing each stage:
  1. Raw loaded pages
  2. Normalized documents
  3. Chunks
  4. Embeddings preview
  5. ChromaDB records/build manifest
  6. Retrieval results
  7. Final answer and citation

### FR-11: Deliverables

The submitted project must include:

- Working prototype link or a demo video of three minutes or less.
- Source list in CSV or Markdown.
- README with setup steps, scope, and known limits.
- Sample Q&A file with five to ten queries, answers, and links.
- Disclaimer snippet used in the UI.
- Generated stage artifacts for the RAG demo.

---

## 9. Non-Functional Requirements

### NFR-1: Accuracy

- Answers must be grounded only in retrieved approved-source content.
- Unsupported answers should be refused.
- No computed or inferred returns.

### NFR-2: Transparency

- Every answer must include one source link and a freshness line.
- Every pipeline stage must have an inspectable stored artifact.

### NFR-3: Safety

- No advice, no PII, no performance claims.
- Refusals must be polite and factual.

### NFR-4: Reproducibility

- A fresh run with the same config and source content should produce the same corpus artifacts.
- Model names, chunking settings, and collection names must be recorded.

### NFR-5: Latency

- Prototype target: under ten seconds for a typical query, excluding cold model download time.

### NFR-6: Portability

- Prefer a local-first setup with Python, Streamlit or equivalent lightweight UI, ChromaDB, and `.env`-based secrets.
- Provide setup instructions for Windows and macOS/Linux.

---

## 10. Proposed Architecture

```text
Approved URLs
    -> 1. Data Loading       -> raw_pages/
    -> 2. Normalization      -> documents/
    -> 3. Chunking           -> chunks/
    -> 4. Embedding          -> embeddings/
    -> 5. ChromaDB Index     -> chroma_db/ + build_manifest.json
    -> 6. Retrieval          -> retrieval_traces/
    -> 7. LLM Generation     -> answer_traces/
    -> 8. UI + Inspector
```

Recommended module layout:

```text
project/
  config.yaml
  .env.example
  data/
    raw_pages/
    documents/
    chunks/
    embeddings/
    chroma_db/
    build_manifest.json
    retrieval_traces/
    answer_traces/
  src/
    loader.py
    normalizer.py
    chunker.py
    embedder.py
    vector_store.py
    retriever.py
    generator.py
    safety.py
    app.py
  docs/
    source_list.csv
    sample_qa.md
    disclaimer.md
  README.md
  PRD.md
```

---

## 11. Phased Implementation Plan

### Phase 0 — Project setup

- Create project structure.
- Add `config.yaml` and `.env.example`.
- Add dependency management.
- Define artifact schemas.

**Exit criteria:** Config and storage paths are in place; no secrets are committed.

### Phase 1 — Data loading

- Implement scraper for exactly five URLs.
- Store raw pages and metadata.
- Add failure handling and content hashes.

**Exit criteria:** Five raw page artifacts exist and no internal links were fetched.

### Phase 2 — Data normalization and chunking

- Convert raw pages to clean text while preserving headings/tables.
- Implement configurable heading-aware chunking.
- Store chunk artifacts.

**Exit criteria:** Every chunk has traceable `source_url` and `section_heading`.

### Phase 3 — Embedding

- Load configurable embedding model, default `all-MiniLM-L6-v2`.
- Generate and store embeddings for all chunks.

**Exit criteria:** Embedding count matches chunk count and model metadata is recorded.

### Phase 4 — ChromaDB indexing

- Create or rebuild the configured collection.
- Upsert chunk text, vectors, and metadata.
- Write build manifest.

**Exit criteria:** Collection is queryable and contains only chunks from the configured build.

### Phase 5 — Retrieval

- Implement query embedding and top-k search.
- Apply metadata filters and similarity threshold.
- Store retrieval traces.

**Exit criteria:** Sample queries retrieve correct scheme/page chunks with scores visible.

### Phase 6 — Generation and guardrails

- Configure Groq/LLM provider.
- Implement factual prompt, refusal prompt, PII checks, and answer validation.
- Enforce three-sentence and citation rules.

**Exit criteria:** Factual queries answer with one citation; advice queries refuse; PII queries are rejected.

### Phase 7 — UI and pipeline inspector

- Build welcome screen, examples, disclaimer, chat, and stage viewer.
- Show artifacts from all stages.

**Exit criteria:** Demo can show loading through final answer in one flow.

### Phase 8 — Evaluation and documentation

- Create five to ten sample Q&As.
- Write source list and README.
- Run acceptance tests.
- Record known limits.

**Exit criteria:** All deliverables are present and acceptance criteria pass.

---

## 12. Acceptance Criteria

1. The loader fetches exactly the five configured URLs and follows no internal links.
2. Each loaded page has a stored raw artifact with URL, timestamp, status, and hash.
3. Chunks are stored explicitly and traceable to source URL and section.
4. Embeddings are stored explicitly and use the config-defined model.
5. ChromaDB collection is configurable, persisted, and rebuildable.
6. Query embedding uses the same model as ingestion.
7. Every factual answer contains exactly one source link.
8. Every factual answer contains `Last updated from sources: <date>`.
9. Every factual answer is three sentences or fewer.
10. Advice, prediction, comparison, and portfolio questions receive polite factual refusals.
11. PII-containing queries are rejected and not logged in raw form.
12. No answer includes computed returns, performance claims, or advice.
13. The UI displays the disclaimer **“Facts-only. No investment advice.”**
14. The UI shows stored outputs for all major RAG stages.
15. README setup instructions work from a clean environment.
16. Source list, sample Q&A, and disclaimer snippet are submitted.

---

## 13. Example UI Copy

### Welcome

> Ask factual questions about the configured HDFC mutual fund pages.

### Example questions

1. What is the expense ratio of HDFC Large Cap Fund Direct Growth?
2. What is the lock-in period for HDFC ELSS Tax Saver Fund?
3. How do I download a capital-gains statement?

### Disclaimer

> Facts-only. No investment advice.

### Answer format

```text
<1–3 factual sentences>

Source: <one approved URL>
Last updated from sources: <YYYY-MM-DD>
```

### Refusal format

```text
I can only provide factual information from the approved sources and cannot recommend whether to buy or sell. You can review scheme facts here: <approved educational URL>.
```

---

## 14. Known Limits

- The corpus is limited to five Groww pages; facts not present there cannot be answered.
- Groww pages may change or be dynamically rendered, requiring re-scraping or parser updates.
- The assistant cannot verify real-time NAVs, scheme changes, or regulatory updates.
- The assistant does not calculate returns or compare performance.
- The assistant cannot answer personal or account-specific questions.
- The specified Groq model name should be verified against the provider’s current model list before final setup.

---

## 15. Risks and Mitigations

| Risk | Mitigation |
|---|---|
| Source scope conflict: five pages vs. 15–25 URLs | Use five configured pages for MVP; confirm additional URLs before adding |
| Dynamic page content blocks scraping | Store fetch failures clearly; support manual HTML fallback from approved pages |
| Hallucinated facts | Restrict generation to retrieved chunks; refuse if evidence is weak |
| Multiple citations reduce clarity | Require exactly one source link per answer |
| PII leakage | Pre-query PII detection and redacted trace logging |
| Stale corpus | Record fetch timestamps and support rebuild |
| Model name unavailable on Groq | Keep model in `.env`; verify provider model ID during setup |
| Unintended advice | Prompt guardrails plus refusal classifier and acceptance testing |

---

## 16. Open Questions

1. Should the source list contain only the five approved URLs, or does the exercise require 15–25 URLs? If 15–25 are required, which additional URLs are approved for scraping?
2. Should “official public pages” mean Groww pages only for this exercise, or must sources come from AMC/SEBI/AMFI domains?
3. Is `qwen/qwen3.8-27b` the exact Groq model ID to use, or should it be replaced with the provider’s current equivalent?
4. Which approved link should be used as the educational redirect for advice refusals?
5. Should the prototype be hosted as an app, or is a notebook/demo video acceptable?
