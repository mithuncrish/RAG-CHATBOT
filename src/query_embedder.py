"""Query embedding for deployment.

Default local behavior uses sentence-transformers (same model as ingestion).
For Vercel, set QUERY_EMBED_PROVIDER=openai-compatible and provide an embedding
endpoint/model that matches the vector space of ``data/index/vectors.npy``.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

import requests


def _openai_compatible_embed(texts: List[str], cfg: Dict[str, Any]) -> List[List[float]]:
    base = os.getenv("EMBEDDING_API_BASE", "https://api.openai.com/v1").rstrip("/")
    api_key = os.getenv("EMBEDDING_API_KEY") or os.getenv("OPENAI_API_KEY") or os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("Missing EMBEDDING_API_KEY (or OPENAI_API_KEY/GROQ_API_KEY) for query embeddings.")
    model = os.getenv("EMBEDDING_MODEL") or cfg.get("embedding", {}).get("query_model")
    if not model:
        raise RuntimeError("Missing EMBEDDING_MODEL. It must match the embedding model used to build data/index.")
    response = requests.post(
        f"{base}/embeddings",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        json={"model": model, "input": texts},
        timeout=30,
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Embedding request failed ({response.status_code}): {response.text[:300]}")
    payload = response.json()
    data = sorted(payload.get("data", []), key=lambda item: item.get("index", 0))
    return [item["embedding"] for item in data]


def embed_query(query: str, cfg: Dict[str, Any]) -> List[float]:
    provider = str(cfg.get("embedding", {}).get("query_provider") or os.getenv("QUERY_EMBED_PROVIDER", "local")).lower()
    if provider in {"openai-compatible", "openai", "groq", "api"}:
        return _openai_compatible_embed([query], cfg)[0]

    from . import embedder

    return embedder.embed_query(query, cfg)
