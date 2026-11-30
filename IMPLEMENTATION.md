# Implementation Guide

A simple, step-by-step build guide for the facts-only HDFC Mutual Fund RAG assistant. Details are in `PRD.md` and `ARCHITECTURE.md`.

---

## 1. Creating the Directory

Create this structure first:

```text
rag/
  config.yaml
  .env.example
  .gitignore
  requirements.txt
  README.md
  PRD.md
  ARCHITECTURE.md
  src/
    config.py       # loads config.yaml + .env
    loader.py       # scraping
    normalizer.py   # clean text
    chunker.py      # chunking
    embedder.py     # embedding
    vector_store.py # ChromaDB
    retriever.py    # retrieval logic
    generator.py    # LLM answers
    safety.py       # guardrails
    pipeline.py     # runs ingestion stages
    app.py          # UI
  data/
    raw_pages/ documents/ chunks/ embeddings/ chroma_db/
    retrieval_traces/ answer_traces/ build_manifest.json
  docs/
    source_list.csv  sample_qa.md  disclaimer.md
  tests/
```

**Setup steps**
1. `python -m venv .venv` and activate it.
2. `pip install -r requirements.txt` — include `pyyaml`, `python-dotenv`, `requests`, `beautifulsoup4`, `lxml`, `sentence-transformers`, `chromadb`, `groq`, `streamlit`, `pytest`.
3. Copy `.env.example` to `.env`; add `GROQ_API_KEY` and verify `GROQ_MODEL`.
4. Put all five URLs, paths, chunk settings, embedding model, DB settings, top-k, threshold, and LLM provider in `config.yaml`. Never hard-code URLs, models, or secrets.
5. Add `.env`, `data/`, `__pycache__/` to `.gitignore`.

**Check:** `python -c "from src.config import load_config; print(len(load_config()['sources']['urls']))"` prints `5`.

---

## 2. Loading Documents / Scraping (`src/loader.py`)

This is the first data step — run it before normalization or chunking.

- Read the five URLs from `config.yaml` only. Do **not** follow links found inside pages.
- GET each URL with a timeout, retry, and a clear `User-Agent`.
- Save one raw file per page: `data/raw_pages/<doc_id>.json` with:
  `doc_id`, `source_url`, `fetched_at`, `http_status`, `content_hash` (SHA-256), `page_title`, `raw_html`, `fetch_error`.
- On failure, still write the file with `fetch_error` set. Never silently skip a page.

**Check:** five raw files exist; failed pages are marked; no internal links were fetched.

---

## 3. Loading the Document (`src/normalizer.py`)

Load the scraped pages from disk and convert them into clean structured text before chunking.

- Read `data/raw_pages/*.json` and skip ones with `fetch_error`.
- Parse HTML with BeautifulSoup; remove scripts, styles, nav, footer.
- Keep headings and tables (facts like expense ratio and exit load are often in tables).
- Save `data/documents/<doc_id>.json` with ordered `sections` of `{heading, blocks}` where each block is text or a table.

**Check:** at least one table block is preserved; every document carries `source_url` and `fetched_at` from the loaded page.

---

## 4. Chunking (`src/chunker.py`)

- Strategy: heading-aware. Split at section/table boundaries first; only split long text by size with overlap. Never split a table row.
- Use settings from `config.yaml` (`max_chars`, `overlap_chars`, `strategy`).
- Save all chunks to `data/chunks/chunks.jsonl`. Each chunk has:
  `chunk_id`, `doc_id`, `chunk_index`, `text`, `section_heading`, `source_url`, `fetched_at`, `chunking_strategy`, `token_count`, `char_count`.
- Make `chunk_id` deterministic, e.g. `sha256(doc_id + chunk_index + text)[:12]`, so rebuilds are reproducible.

**Check:** every chunk has a source URL and section; re-running produces identical IDs.

---

## 5. Embedding (`src/embedder.py`)

- Load the model from config (default `sentence-transformers/all-MiniLM-L6-v2`).
- Encode all chunk texts and save `data/embeddings/embeddings.jsonl` with:
  `chunk_id`, `embedding_model`, `model_revision`, `dimension`, `vector`.
- Cache the loaded model so queries are fast.
- Use the **same** config-loading function for both ingestion and queries (`get_embedding_config()`), so query and document vectors match.

**Check:** number of embeddings equals number of chunks; all vectors have the same dimension (384 for the default model).

---

## 6. Storing Data in Vector DB (`src/vector_store.py`)

- Use ChromaDB at the configured path and collection name.
- **Clean rebuild:** delete the collection first, then add all chunks with vectors and metadata (`doc_id`, `source_url`, `section_heading`, `fetched_at`). This prevents old chunks from mixing with new ones.
- Write `data/build_manifest.json` with source URLs, fetch timestamps, content hashes, chunking config, embedding model/revision, collection name, build timestamp, and record counts.

Run the whole ingestion with: `python -m src.pipeline --stage all` (load → normalize → chunk → embed → index).

**Check:** collection is queryable; rebuild removes stale chunks; manifest matches actual counts.

---

## 7. Retrieval Logic (`src/retriever.py` + `src/generator.py`)

**Retrieval**
1. Run guardrails first (see §9). Reject PII and advice questions before retrieval.
2. Embed the query with the same model as ingestion.
3. Search ChromaDB for `top_k` chunks; apply a `doc_id` filter if the query names a scheme; drop results below `min_similarity`.
4. If nothing remains, answer "not found in approved sources".
5. Save `data/retrieval_traces/<trace_id>.json` with redacted query, candidate IDs, scores, and selected chunks.

**Generation**
- Call Groq (primary) using the model from `.env`; other providers are configurable.
- Prompt rules: answer only from retrieved chunks, max three sentences, exactly one source link, add `Last updated from sources: <date>`, no advice or performance claims.
- Validate the answer: sentence count, one approved URL, freshness line format, no banned phrases. Retry once with a stricter prompt, then fall back to a safe "not found" answer.
- Save `data/answer_traces/<trace_id>.json` with prompt version, model, answer, citation, and freshness date.

**Answer format**
```text
<1-3 factual sentences>

Source: <one approved URL>
Last updated from sources: <YYYY-MM-DD>
```

---

## 8. UI (`src/app.py`)

Build with Streamlit:

- Welcome line: "Ask factual questions about the configured HDFC mutual fund pages."
- Three example questions and a visible disclaimer: **"Facts-only. No investment advice."**
- Chat input and answer area; factual answers show one clickable citation and the freshness line.
- Pipeline inspector with seven sections:
  1. Raw loaded pages
  2. Normalized documents
  3. Chunks
  4. Embeddings preview (model, dimension, first few vector values)
  5. ChromaDB records + build manifest
  6. Retrieval results (latest trace)
  7. Final answer and citation (latest trace)
- Add a "Rebuild index" button that reruns ingestion.
- Cache config, embedding model, and DB client so a typical query stays under 10 seconds.

Run with: `streamlit run src/app.py`.

---

## 9. Edge Cases and Guardrail Tests (`src/safety.py` + `tests/`)

### Edge cases to handle

| Case | Expected behavior |
|---|---|
| Page fetch fails or is blocked | Save artifact with `fetch_error`; continue with other pages |
| Page content is dynamic/empty | Mark as failed; allow manual HTML fallback from an approved page |
| Table split across chunks | Keep table rows intact; if too large, split between rows |
| Query names a scheme | Filter chunks by matching `doc_id` before scoring |
| No chunk passes threshold | Facts-only "not found in approved sources" answer |
| Multiple chunks support the answer | Still return exactly one citation URL |
| Answer has 0 or >3 sentences, 0 or >1 links, bad freshness line, or claim wording | Validation fails; strict retry, then safe fallback |
| Groq model ID invalid or key missing | Error at setup with clear message; keep model in `.env` |
| Stale index after source change | Clean rebuild using the manifest |
| PII in a query | Reject with privacy message; do not log raw query or place it in a prompt |
| Advice / prediction / comparison / portfolio query | Polite facts-only refusal with one approved link |
| Out-of-scope fact | "Not found in approved sources" |

### Guardrails (`src/safety.py`)

- **PII detection:** regex for PAN, Aadhaar, account numbers, OTP, email, phone. `detect_pii()` returns matched types only; `redact_pii()` replaces values with `[REDACTED:<TYPE>]` before any trace write.
- **Intent detection:** keyword rules for advice ("should I buy"), prediction ("will it give good returns"), comparison ("which is best", "compare returns"), portfolio ("build a portfolio").
- **Refusal:** fixed polite text plus `cfg["llm"]["refusal_link"]` from approved sources.

### Test cases (pytest)

| Test | Assertion |
|---|---|
| Config | Five URLs loaded; no secrets in config |
| Loader, success | All eight artifact fields present; hash matches content |
| Loader, failure | `fetch_error` set, file still written |
| No link following | No `href` crawl logic; only configured URLs requested |
| Normalizer | Headings and a table block preserved |
| Chunker | All required fields; deterministic IDs; rows not split |
| Embedder | Count parity; consistent dimension; same model config as query path |
| Vector store | Rebuild leaves no stale IDs; manifest fields present |
| Retrieval | Correct scheme chunks returned above threshold; none below threshold |
| PII guard | `test@example.com`, PAN, Aadhaar, phone detected and redacted; no raw value in traces |
| Intent guard | Advice/prediction/comparison/portfolio queries classified and refused before LLM call |
| Answer validation | Rejects >3 sentences, multiple/zero URLs, wrong freshness format, banned claim phrases |
| End to end | Sample factual query: ≤3 sentences, exactly one approved link, freshness line; advice query refuses; PII query rejected |

Run with: `pytest -q`.

---

## 10. Final Deliverables

- Working app or demo video (≤3 minutes)
- `docs/source_list.csv`, `docs/sample_qa.md` (5–10 queries), `docs/disclaimer.md`
- Generated stage artifacts in `data/`
- README with setup, scope, known limits, and the unresolved PRD open questions
