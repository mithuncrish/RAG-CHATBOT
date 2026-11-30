"""Streamlit UI for the facts-only HDFC Mutual Fund RAG assistant.

Run with:  streamlit run src/app.py

Chat tab: safety gate -> retrieval -> grounded generation, with a rich answer
card, one clickable citation, grounding metadata, and a reset action.
Pipeline inspector: seven stored-stage views plus query-ID lookup.
Config, the embedding model, and the ChromaDB client are cached for latency.
"""

from __future__ import annotations

import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

# `streamlit run src/app.py` puts src/ on sys.path; add the project root so that
# `from src...` imports work from either invocation style.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src import embedder, generator, retriever, safety, vector_store
from src.chunker import read_chunks
from src.config import ensure_dirs, get_embedding_config, load_config, load_env
from src.embedder import read_embeddings
from src.loader import doc_id_from_url
from src.pipeline import run_ingestion

WELCOME = "Ask factual questions about the configured HDFC mutual fund pages."
DISCLAIMER = "Facts-only. No investment advice."
EXAMPLES = (
    "What is the expense ratio of HDFC Large Cap Fund Direct Growth?",
    "What is the lock-in period for HDFC ELSS Tax Saver Fund?",
    "How do I download a capital-gains statement?",
)
_URL_PATTERN = re.compile(r"https?://[^\s<>)\]]+")

_CSS = """
<style>
.rag-header { display:flex; align-items:center; gap:8px; padding:4px 0 10px; }
.rag-wordmark { font-size:20px; font-weight:800; color:#0b5fff; letter-spacing:-0.5px; }
.rag-dot { width:7px; height:7px; border-radius:50%; background:#16a34a; display:inline-block; }
.rag-title { font-size:16px; font-weight:600; }
.rag-pill { padding:3px 9px; border-radius:999px; font-size:11px; font-weight:700; }
.rag-pill.teal { background:#e0f7f4; color:#0f766e; }
.rag-pill.gray { background:#f1f5f9; color:#475569; }
.rag-beacon { width:6px; height:6px; border-radius:50%; background:#16a34a; display:inline-block; margin-right:5px; }
.side-head { display:flex; align-items:center; justify-content:space-between; font-weight:700; font-size:14px; }
.verified { background:#dcfce7; color:#166534; font-size:11px; padding:2px 7px; border-radius:999px; }
.source-card { border:1px solid #e2e8f0; border-left:3px solid #94a3b8; border-radius:8px; padding:8px 10px; margin:8px 0; background:#fff; }
.source-card.active { border-left-color:#16a34a; }
.source-name { font-size:12px; font-weight:700; color:#0f172a; }
.source-badge { float:right; font-size:10px; color:#64748b; }
.source-badge.active { color:#166534; font-weight:700; }
.source-url { font-size:10px; color:#64748b; word-break:break-all; margin-top:3px; }
.source-meta { font-size:10px; color:#94a3b8; margin-top:2px; text-transform:uppercase; letter-spacing:.4px; }
.guardrail { border:1px solid #bbf7d0; background:#f0fdf4; border-radius:8px; padding:9px 10px; margin-top:10px; font-size:11px; color:#166534; }
.answer-card { border:1px solid #e2e8f0; border-radius:12px; padding:14px; margin:6px 0; background:#fff; }
.answer-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:8px; }
.badge-fact { background:#e0f7f4; color:#0f766e; font-size:11px; font-weight:700; padding:3px 8px; border-radius:999px; }
.badge-refusal { background:#fef3c7; color:#92400e; font-size:11px; font-weight:700; padding:3px 8px; border-radius:999px; }
.answer-time { font-size:10px; color:#94a3b8; }
.answer-body { font-size:14px; line-height:1.55; color:#0f172a; }
.citation-card { display:flex; justify-content:space-between; align-items:center; gap:10px; border:1px solid #e2e8f0; border-radius:8px; padding:9px 11px; margin:12px 0 8px; background:#f8fafc; }
.citation-title { font-size:12px; font-weight:700; color:#0f172a; }
.citation-url { font-size:10px; color:#64748b; word-break:break-all; max-width:420px; }
.citation-link { font-size:12px; font-weight:700; color:#0b5fff; text-decoration:none; white-space:nowrap; }
.caption { font-size:10px; color:#94a3b8; margin:2px 0; }
</style>
"""


@st.cache_resource(show_spinner=False)
def cached_config() -> Dict[str, Any]:
    """Load config.yaml and .env once per app session."""
    cfg = load_config()
    load_env()
    return cfg


@st.cache_resource(show_spinner=False)
def cached_embedding_model(model_name: str, revision: str | None):
    """Warm the same cached model that ingestion and queries use."""
    return embedder.get_model(model_name, revision)


def source_title(doc_id: str) -> str:
    """Human-readable title derived from an approved URL's document ID."""
    if doc_id.startswith("amc-"):
        return "HDFC Mutual Fund — AMC overview"
    words = doc_id.split("-")
    while words and words[-1] in {"direct", "growth", "plan"}:
        words.pop()
    return " ".join(words).title()


def guidelines_body() -> None:
    st.markdown(
        """
        **Grounding rules**
        - Facts only from the five approved Groww pages.
        - Exactly one approved citation per answer.
        - No investment advice or return/performance claims.
        - PII is redacted before logging and retrieval.

        **Display rules**
        - PII-blocked inputs appear only as `[REDACTED:<TYPE>]`.
        - Every factual answer ends with a source timestamp.
        - The citation card is the single clickable source link.
        """
    )
    if st.button("Close", key="guidelines-close"):
        st.rerun()


if hasattr(st, "dialog"):
    @st.dialog("Guidelines")
    def guidelines_dialog() -> None:
        guidelines_body()
else:  # older Streamlit versions
    def guidelines_dialog() -> None:
        with st.expander("Guidelines", expanded=True):
            guidelines_body()


def header_view() -> None:
    """Branded top bar with status, reset, and guidelines actions."""
    st.markdown(_CSS, unsafe_allow_html=True)
    left, right = st.columns([5, 2])
    with left:
        st.markdown(
            '<div class="rag-header">'
            '<span class="rag-wordmark">Groww</span><span class="rag-dot"></span>'
            '<span class="rag-title">MF Facts Assistant</span>'
            '<span class="rag-pill teal">✦ Strict Fact-Engine</span>'
            '<span class="rag-pill gray"><span class="rag-beacon"></span>Grounding Active</span>'
            "</div>",
            unsafe_allow_html=True,
        )
    with right:
        reset_col, guide_col = st.columns(2)
        if reset_col.button("Reset Session", key="reset-session"):
            st.session_state["history"] = []
            st.session_state.pop("pending_question", None)
            st.session_state["inspector_query_id"] = ""
            st.rerun()
        if guide_col.button("Guidelines", key="guidelines-open"):
            guidelines_dialog()


def sources_sidebar(cfg: Dict[str, Any]) -> None:
    """Show the five approved sources and the guardrail summary."""
    with st.sidebar:
        st.markdown(
            '<div class="side-head"><span>Knowledge Sources</span>'
            f'<span class="verified">{len(cfg["sources"]["urls"])} Verified</span></div>',
            unsafe_allow_html=True,
        )
        st.caption("Real-time indexing strictly sourced from the five approved Groww pages.")
        raw_dir = Path(cfg["paths"]["raw_pages"])
        for url in cfg["sources"]["urls"]:
            doc_id = doc_id_from_url(url)
            active = doc_id.startswith("amc-")
            st.markdown(
                '<div class="source-card{}">'
                '<div class="source-name">{}</div>'
                '<span class="source-badge{}">{}</span>'
                '<div class="source-url">{}</div>'
                '<div class="source-meta">{}</div>'
                "</div>".format(
                    " active" if active else "",
                    html.escape(source_title(doc_id)),
                    " active" if active else "",
                    "Active" if active else "Indexed",
                    html.escape(url),
                    html.escape("AMC overview" if active else "Scheme page"),
                ),
                unsafe_allow_html=True,
            )
        st.markdown(
            '<div class="guardrail"><b>✓ Zero Hallucination Filter</b><br>'
            "Queries exceeding factual boundaries return a strict deflection "
            "without assumptions or speculation.</div>",
            unsafe_allow_html=True,
        )


def rebuild_sidebar(cfg: Dict[str, Any]) -> None:
    with st.sidebar:
        st.header("Index controls")
        manifest_path = Path(cfg["paths"]["build_manifest"])
        if manifest_path.exists():
            manifest = _load_json(manifest_path) or {}
            st.caption(
                f"Collection: {manifest.get('collection_name', 'unknown')}  ·  "
                f"Chunks indexed: {manifest.get('indexed_count', 'unknown')}"
            )
            st.caption(f"Last build: {manifest.get('build_timestamp', 'unknown')}")
        if st.button("Rebuild index", key="rebuild-index"):
            with st.spinner("load → normalize → chunk → embed → index..."):
                try:
                    run_ingestion(cfg, ("load", "normalize", "chunk", "embed", "index"))
                    vector_store.clear_client_cache()
                    vector_store.get_client(cfg)  # warm the fresh client
                    st.success("Clean rebuild complete. The collection was recreated.")
                except Exception as exc:
                    st.error(f"Rebuild failed: {exc}")


def render_answer(result: Dict[str, Any]) -> None:
    """Answer card: badge, body, one citation link, footer, grounding metadata."""
    answer = result.get("answer", "") or ""
    parsed = safety.parse_answer(answer)
    status = result.get("outcome") or result.get("status") or "ok"
    refusal = status in {"rejected", "not_found"} or bool(result.get("used_fallback"))
    badge_class = "badge-refusal" if refusal else "badge-fact"
    badge_text = "● Refusal / Redirect" if refusal else "● Verified Scheme Fact"
    body = " ".join(parsed["sentences"]) if parsed["sentences"] else answer

    citation = parsed["citation_url"] or result.get("citation_url", "")
    if not citation:
        urls = [url.rstrip(".,;") for url in _URL_PATTERN.findall(answer)]
        citation = urls[0] if urls else ""
    citation_path = urlsplit(citation).path if citation else ""
    link = ""
    if citation.startswith("https://"):
        link = (
            f'<a class="citation-link" href="{html.escape(citation, quote=True)}" '
            'target="_blank" rel="noopener noreferrer">Open Page ↗</a>'
        )
    freshness = parsed["freshness_date"] or result.get("freshness_date", "")
    footer = f"Last updated from sources: {freshness}" if freshness else ""
    query_id = result.get("query_id") or result.get("trace_id") or ""

    st.markdown(
        '<div class="answer-card">'
        '<div class="answer-head">'
        f'<span class="{badge_class}">{badge_text}</span>'
        f'<span class="answer-time">Grounded Registry · {html.escape(query_id)}</span>'
        "</div>"
        f'<div class="answer-body">{html.escape(body)}</div>'
        '<div class="citation-card"><div>'
        '<div class="citation-title">Groww Mutual Funds</div>'
        f'<div class="citation-url">{html.escape(citation_path)}</div>'
        f"</div>{link}</div>"
        f'<div class="caption">{html.escape(DISCLAIMER)}</div>'
        f'<div class="caption">{html.escape(footer)}</div>'
        "</div>",
        unsafe_allow_html=True,
    )

    metadata = {
        "query_id": query_id,
        "classification": result.get("classification"),
        "outcome": status,
        "refusal_reason": result.get("refusal_reason"),
        "generation_mode": result.get("generation_mode"),
        "selected_chunk_ids": result.get("selected_chunk_ids", []),
        "citation": citation or None,
        "validation": result.get("validation") or {
            "passed": result.get("validation_passed"),
            "errors": result.get("validation_errors", []),
        },
    }
    with st.expander("View grounding metadata"):
        st.json(metadata)


def chat_view(cfg: Dict[str, Any]) -> None:
    """Example questions, chat input, answer area, and short chat history."""
    st.subheader("Chat")
    st.caption("Try one of these:")
    columns = st.columns(len(EXAMPLES))
    for column, question in zip(columns, EXAMPLES):
        if column.button(question, key=f"example::{question}"):
            st.session_state["pending_question"] = question
            st.rerun()

    if "history" not in st.session_state:
        st.session_state["history"] = []
    history: List[Dict[str, Any]] = st.session_state["history"]
    for item in history:
        with st.chat_message("user"):
            st.markdown(item["question"])
        with st.chat_message("assistant"):
            render_answer(item["result"])

    # Always instantiate the widget: skipping it on a click-driven rerun makes
    # Streamlit remove the chat input from the frontend until the next rerun.
    pending = st.session_state.pop("pending_question", None)
    typed = st.chat_input("Ask a factual question about expense ratios, exit loads, lock-ins...")
    question = pending or typed

    if not question:
        return

    display_question = safety.redact_pii(question)
    with st.chat_message("user"):
        st.markdown(display_question)
    with st.chat_message("assistant"):
        with st.spinner("Verifying against approved sources..."):
            try:
                result = generator.answer_query(cfg, question)
            except Exception as exc:
                st.error(f"Could not answer this question: {exc}")
                st.caption(
                    "Check that .env contains GROQ_API_KEY and GROQ_MODEL, and that the "
                    "index was built with `python -m src.pipeline --stage all`."
                )
                return
        render_answer(result)
    history.append({"question": display_question, "result": result})
    st.session_state["inspector_query_id"] = result.get("query_id", "")


def _load_json(path: Path) -> Dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:
        st.error(f"Could not read {path.name}: {exc}")
        return None


def _trace_by_id(cfg: Dict[str, Any], path_key: str, trace_id: str) -> Dict[str, Any] | None:
    if not trace_id:
        return None
    path = Path(cfg["paths"][path_key]) / f"{trace_id.strip()}.json"
    if not path.exists():
        st.warning(f"No artifact found for Query ID {trace_id}.")
        return None
    return _load_json(path)


def raw_pages_view(cfg: Dict[str, Any]) -> None:
    files = sorted(Path(cfg["paths"]["raw_pages"]).glob("*.json"))
    st.caption(f"{len(files)} raw page artifacts")
    if not files:
        st.info("No raw pages yet. Use 'Rebuild index' in the sidebar.")
        return
    name = st.selectbox("Raw page", [path.name for path in files], key="inspector-raw")
    artifact = _load_json(Path(cfg["paths"]["raw_pages"]) / name)
    if not artifact:
        return
    if artifact.get("fetch_error"):
        st.error(f"Fetch error: {artifact['fetch_error']}")
    st.json({key: value for key, value in artifact.items() if key != "raw_html"})
    with st.expander("raw_html preview"):
        st.text((artifact.get("raw_html") or "")[:3000])


def documents_view(cfg: Dict[str, Any]) -> None:
    files = sorted(Path(cfg["paths"]["documents"]).glob("*.json"))
    st.caption(f"{len(files)} normalized documents")
    if not files:
        st.info("No normalized documents yet.")
        return
    name = st.selectbox("Document", [path.name for path in files], key="inspector-doc")
    document = _load_json(Path(cfg["paths"]["documents"]) / name)
    if not document:
        return
    st.json({key: value for key, value in document.items() if key != "sections"})
    sections = document.get("sections", [])
    st.caption(f"{len(sections)} sections")
    for index, section in enumerate(sections):
        with st.expander(f"{index + 1}. {section.get('heading', '')} ({len(section.get('blocks', []))} blocks)"):
            for block in section.get("blocks", []):
                st.markdown(f"**{block.get('type', 'text')}**")
                st.text((block.get("content", ""))[:2000])


def chunks_view(cfg: Dict[str, Any]) -> None:
    chunks = read_chunks(cfg)
    st.caption(f"{len(chunks)} chunks")
    if not chunks:
        st.info("No chunks yet.")
        return
    st.dataframe(
        [
            {
                "chunk_id": chunk["chunk_id"],
                "doc_id": chunk["doc_id"],
                "section_heading": chunk["section_heading"],
                "char_count": chunk["char_count"],
                "source_url": chunk["source_url"],
            }
            for chunk in chunks
        ],
        hide_index=True,
    )
    chunk_id = st.selectbox("Chunk", [chunk["chunk_id"] for chunk in chunks], key="inspector-chunk")
    selected = next(chunk for chunk in chunks if chunk["chunk_id"] == chunk_id)
    st.text_area("Chunk text", selected["text"], height=180)
    st.json(selected)


def embeddings_view(cfg: Dict[str, Any]) -> None:
    records = read_embeddings(cfg)
    embedding_cfg = get_embedding_config(cfg)
    st.json({
        "embedding_model": embedding_cfg["model"],
        "configured_revision": embedding_cfg["revision"],
        "normalize": embedding_cfg["normalize"],
        "stored_records": len(records),
    })
    if not records:
        st.info("No embeddings yet.")
        return
    first = records[0]
    st.json({
        "chunk_id": first["chunk_id"],
        "embedding_model": first["embedding_model"],
        "model_revision": first["model_revision"],
        "dimension": first["dimension"],
        "first_vector_values": [round(value, 6) for value in first["vector"][:8]],
    })


def chroma_view(cfg: Dict[str, Any]) -> None:
    st.json(vector_store.get_collection_stats(cfg))
    manifest_path = Path(cfg["paths"]["build_manifest"])
    if manifest_path.exists():
        st.markdown("**Build manifest**")
        st.json(_load_json(manifest_path))
    else:
        st.info("No build manifest yet.")
    try:
        client = vector_store.get_client(cfg)
        collection = client.get_collection(cfg["vector_db"]["collection_name"])
        sample = collection.get(limit=5, include=["metadatas", "documents"]) or {}
        st.markdown(f"**First {len(sample.get('ids', []))} ChromaDB records**")
        st.dataframe(
            [
                {
                    "id": chunk_id,
                    "doc_id": (metadata or {}).get("doc_id", ""),
                    "section_heading": (metadata or {}).get("section_heading", ""),
                    "source_url": (metadata or {}).get("source_url", ""),
                }
                for chunk_id, metadata in zip(sample.get("ids", []), sample.get("metadatas", []))
            ],
            hide_index=True,
        )
    except Exception as exc:
        st.error(f"ChromaDB records unavailable: {exc}")


def retrieval_view(cfg: Dict[str, Any], trace_id: str = "") -> None:
    trace = _trace_by_id(cfg, "retrieval_traces", trace_id) or retriever.read_latest_trace(cfg)
    if not trace:
        st.info("No retrieval trace yet. Ask a question first.")
        return
    st.json({
        "trace_id": trace.get("trace_id"),
        "timestamp": trace.get("timestamp"),
        "query": trace.get("query"),
        "filter_used": trace.get("filter_used"),
        "status": trace.get("status"),
        "found": trace.get("found"),
        "candidate_count": len(trace.get("candidates", [])),
        "selected_count": len(trace.get("selected", [])),
    })
    with st.expander("Full retrieval trace"):
        st.json(trace)


def answer_view(cfg: Dict[str, Any], trace_id: str = "") -> None:
    trace = _trace_by_id(cfg, "answer_traces", trace_id) or generator.read_latest_answer_trace(cfg)
    if not trace:
        st.info("No answer trace yet. Ask a question first.")
        return
    render_answer({
        "answer": trace.get("validated_answer", ""),
        "outcome": trace.get("status", "ok"),
        "query_id": trace.get("trace_id"),
        "classification": trace.get("status"),
        "refusal_reason": None,
        "generation_mode": trace.get("prompt_template_version"),
        "selected_chunk_ids": trace.get("selected_chunk_ids", []),
        "citation_url": trace.get("citation_url"),
        "freshness_date": trace.get("freshness_date"),
        "validation_passed": trace.get("validation_passed"),
        "validation_errors": trace.get("validation_errors", []),
        "used_fallback": trace.get("used_fallback", False),
    })
    st.json({
        "trace_id": trace.get("trace_id"),
        "query": trace.get("query"),
        "provider": trace.get("provider"),
        "model": trace.get("model"),
        "prompt_template_version": trace.get("prompt_template_version"),
        "citation_url": trace.get("citation_url"),
        "freshness_date": trace.get("freshness_date"),
        "validation_passed": trace.get("validation_passed"),
        "selected_chunk_ids": trace.get("selected_chunk_ids"),
    })
    with st.expander("Generation"):
        st.json({
            "provider": trace.get("provider"),
            "model": trace.get("model"),
            "prompt_template_version": trace.get("prompt_template_version"),
            "raw_answer": trace.get("raw_answer", ""),
        })
    with st.expander("Validation"):
        st.json({
            "passed": trace.get("validation_passed"),
            "errors": trace.get("validation_errors", []),
            "used_fallback": trace.get("used_fallback", False),
        })


def inspector_view(cfg: Dict[str, Any]) -> None:
    st.subheader("Pipeline inspector")
    st.caption("Read-only artifacts. No recomputation outside the rebuild action.")
    st.text_input(
        "Query ID (optional — filters Retrieval and Final answer artifacts)",
        key="inspector_query_id",
        placeholder="Optional: last answer",
    )
    if st.button("Refresh Artifact", key="refresh-artifact"):
        st.rerun()
    trace_id = st.session_state.get("inspector_query_id", "")
    tabs = st.tabs([
        "1. Raw loaded pages",
        "2. Normalized documents",
        "3. Chunks",
        "4. Embeddings preview",
        "5. ChromaDB + manifest",
        "6. Retrieval results",
        "7. Final answer + citation",
    ])
    views = (
        lambda: raw_pages_view(cfg),
        lambda: documents_view(cfg),
        lambda: chunks_view(cfg),
        lambda: embeddings_view(cfg),
        lambda: chroma_view(cfg),
        lambda: retrieval_view(cfg, trace_id),
        lambda: answer_view(cfg, trace_id),
    )
    for tab, view in zip(tabs, views):
        with tab:
            view()


def main() -> None:
    st.set_page_config(page_title="Groww MF Facts Assistant", layout="wide")
    cfg = cached_config()
    ensure_dirs(cfg)

    # Warm the cached embedding model and DB client so a typical query stays fast.
    embedding_cfg = get_embedding_config(cfg)
    try:
        cached_embedding_model(embedding_cfg["model"], embedding_cfg["revision"])
    except Exception as exc:
        st.warning(f"Embedding model could not be loaded yet: {exc}")
    try:
        vector_store.get_client(cfg)
    except Exception as exc:
        st.warning(f"ChromaDB client could not be opened yet: {exc}")

    header_view()
    sources_sidebar(cfg)
    rebuild_sidebar(cfg)

    st.title("Groww MF Facts Assistant")
    st.markdown(WELCOME)
    st.info(f"**{DISCLAIMER}**")
    st.caption("Grounding: 5 Approved AMC Indexes · Responses are strictly factual and non-promotional.")

    tabs = st.tabs(["Chat", "Pipeline inspector"])
    with tabs[0]:
        chat_view(cfg)
    with tabs[1]:
        inspector_view(cfg)


if __name__ == "__main__":
    main()
