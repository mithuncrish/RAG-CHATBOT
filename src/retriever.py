"""Retrieval stage: safety gate -> query embedding -> ChromaDB -> traced evidence.

Only chunks above ``retrieval.min_similarity`` are selected. When the question
names a scheme, the search is restricted to that ``doc_id`` before scoring.
PII and advice questions are rejected before any embedding or DB call, and all
traces store a redacted query only.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import safety
from .config import ensure_dirs
from .loader import doc_id_from_url
from .schemas import RetrievalTrace

_GENERIC_TOKENS = {"hdfc", "fund", "direct", "growth", "plan", "the", "of", "mutual"}
_MIN_ALIAS_LENGTH = 4


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def default_scheme_aliases(cfg: Dict[str, Any]) -> Dict[str, List[str]]:
    """Derive usable scheme aliases from configured URLs (config overrides these)."""
    aliases: Dict[str, List[str]] = {}
    for url in cfg.get("sources", {}).get("urls", []):
        doc_id = doc_id_from_url(url)
        words = [word for word in doc_id.split("-") if word]
        found = {" ".join(words)}
        meaningful = [word for word in words if word not in _GENERIC_TOKENS]
        found.update(" ".join(pair) for pair in zip(meaningful, meaningful[1:]))
        found.update(word for word in meaningful if len(word) >= _MIN_ALIAS_LENGTH)
        aliases[doc_id] = sorted(found, key=lambda value: (-len(value), value))
    return aliases


def scheme_aliases(cfg: Dict[str, Any]) -> Dict[str, List[str]]:
    """Merge config-provided aliases over the URL-derived defaults."""
    aliases = default_scheme_aliases(cfg)
    configured = cfg.get("retrieval", {}).get("scheme_aliases", {}) or {}
    for doc_id, values in configured.items():
        if isinstance(values, str):
            values = [values]
        aliases.setdefault(doc_id, [])
        aliases[doc_id] = sorted(
            set(aliases[doc_id]) | {str(value).strip() for value in values if str(value).strip()},
            key=lambda value: (-len(value), value),
        )
    return aliases


def detect_scheme_doc_id(query: str, cfg: Dict[str, Any]) -> Optional[str]:
    """Find the configured doc_id named in a query, preferring the longest alias."""
    normalized = re.sub(r"[^a-z0-9]+", " ", (query or "").lower()).strip()
    if not normalized:
        return None

    matches: List[Tuple[int, str]] = []
    for doc_id, aliases in scheme_aliases(cfg).items():
        best = 0
        for alias in aliases:
            words = re.sub(r"[^a-z0-9]+", " ", alias.lower()).split()
            phrase = " ".join(words)
            if len(phrase) < _MIN_ALIAS_LENGTH or phrase in _GENERIC_TOKENS:
                continue
            pattern = r"\b" + r"\s+".join(re.escape(word) for word in words) + r"\b"
            if re.search(pattern, normalized):
                best = max(best, len(phrase))
        if best:
            matches.append((best, doc_id))

    if not matches:
        return None
    # Longest alias wins; doc_id breaks ties so the result is deterministic.
    matches.sort(key=lambda item: (-item[0], item[1]))
    return matches[0][1]


def build_metadata_filter(query: str, cfg: Dict[str, Any]) -> Dict[str, str]:
    """Return the ChromaDB ``where`` filter for a scheme-specific query."""
    doc_id = detect_scheme_doc_id(query, cfg)
    return {"doc_id": doc_id} if doc_id else {}


def _search(cfg: Dict[str, Any], vector: List[float], top_k: int, where: Dict[str, str]) -> List[Dict[str, Any]]:
    """Search via lightweight local index when configured, else ChromaDB."""
    use_local = str(cfg.get("retrieval", {}).get("backend", "chroma")).lower() == "local"
    if use_local:
        from .local_index import search

        return search(cfg, vector, top_k, where)

    from . import vector_store

    collection = vector_store.get_client(cfg).get_collection(cfg["vector_db"]["collection_name"])
    kwargs: Dict[str, Any] = {
        "query_embeddings": [vector],
        "n_results": top_k,
        "include": ["metadatas", "documents", "distances"],
    }
    if where:
        kwargs["where"] = where
    response = collection.query(**kwargs) or {}
    ids = (response.get("ids") or [[]])[0] or []
    distances = (response.get("distances") or [[]])[0] or []
    metadatas = (response.get("metadatas") or [[]])[0] or []
    documents = (response.get("documents") or [[]])[0] or []
    candidates: List[Dict[str, Any]] = []
    for index, chunk_id in enumerate(ids):
        metadata = (metadatas[index] if index < len(metadatas) else {}) or {}
        distance = distances[index] if index < len(distances) else None
        score = round(1.0 - float(distance), 6) if distance is not None else 0.0
        candidates.append(
            {
                "chunk_id": chunk_id,
                "score": score,
                "doc_id": metadata.get("doc_id", ""),
                "section_heading": metadata.get("section_heading", ""),
                "source_url": metadata.get("source_url", ""),
                "fetched_at": metadata.get("fetched_at", ""),
                "text": documents[index] if index < len(documents) else "",
            }
        )
    return candidates


def write_trace(cfg: Dict[str, Any], trace: RetrievalTrace) -> Path | None:
    ensure_dirs(cfg)
    path = Path(cfg["paths"]["retrieval_traces"]) / f"{trace['trace_id']}.json"
    try:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(trace, handle, ensure_ascii=False, indent=2)
        return path
    except OSError:
        return None


def retrieve(cfg: Dict[str, Any], query: str, trace_id: str | None = None) -> RetrievalTrace:
    """Run guardrails, search the index, and persist a redacted retrieval trace."""
    trace_id = trace_id or new_trace_id()
    decision = safety.check_query(query, cfg)

    trace: RetrievalTrace = {
        "trace_id": trace_id,
        "timestamp": utc_now(),
        "query": decision["redacted_query"],
        "filter_used": {},
        "candidates": [],
        "selected": [],
        "found": False,
        "status": decision["status"],
        "rejection": decision["message"] or None,
        "intent": decision["intent"],
    }

    if decision["status"] != "ok":
        write_trace(cfg, trace)  # redacted only; no embed, DB search, or LLM call
        return trace

    filter_used = build_metadata_filter(query, cfg)
    trace["filter_used"] = filter_used

    try:
        from .query_embedder import embed_query

        vector = embed_query(query, cfg)
    except Exception as exc:
        trace["rejection"] = f"Embedding unavailable: {exc}"
        trace["status"] = "error"
        write_trace(cfg, trace)
        return trace

    try:
        top_k = int(cfg["retrieval"]["top_k"])
        candidates = _search(cfg, vector, top_k, filter_used)
    except Exception as exc:
        trace["rejection"] = f"Vector index unavailable: {exc}"
        trace["status"] = "error"
        write_trace(cfg, trace)
        return trace
    threshold = float(cfg["retrieval"]["min_similarity"])
    selected = [
        candidate for candidate in candidates
        if candidate["score"] >= threshold and candidate["text"]
    ]
    selected.sort(key=lambda candidate: (-candidate["score"], candidate["chunk_id"]))

    trace["candidates"] = candidates
    trace["selected"] = selected
    trace["found"] = bool(selected)
    write_trace(cfg, trace)
    return trace


def read_latest_trace(cfg: Dict[str, Any]) -> RetrievalTrace | None:
    """Return the newest retrieval trace for the UI inspector."""
    directory = Path(cfg["paths"]["retrieval_traces"])
    files = sorted(directory.glob("*.json"), key=lambda path: path.stat().st_mtime)
    if not files:
        return None
    with files[-1].open("r", encoding="utf-8") as handle:
        return json.load(handle)
