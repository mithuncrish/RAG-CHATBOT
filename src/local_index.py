"""Lightweight local retrieval index for Vercel/serverless deployment.

Loads precomputed chunk vectors from ``data/index/vectors.npy`` and chunk
metadata from ``data/index/chunks.json``. This avoids torch/sentence-transformers
and ChromaDB at query time; query embeddings come from a configured API.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from .config import PROJECT_ROOT


def _index_dir(cfg: Dict[str, Any]) -> Path:
    paths = cfg.get("paths", {})
    # Preferred: explicit index dir; fallback: alongside embeddings.
    raw = paths.get("index_dir") or paths.get("local_index")
    if raw:
        path = Path(raw)
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()
    emb = Path(paths.get("embeddings", PROJECT_ROOT / "data/embeddings/embeddings.jsonl"))
    return emb.resolve().parent.parent / "index"


@lru_cache(maxsize=4)
def _load(index_dir: str):
    base = Path(index_dir)
    vectors = np.load(base / "vectors.npy")
    if vectors.dtype != np.float32:
        vectors = vectors.astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    vectors = vectors / norms
    chunks = json.loads((base / "chunks.json").read_text(encoding="utf-8"))
    return vectors, chunks


def load_index(cfg: Dict[str, Any]):
    return _load(str(_index_dir(cfg)))


def search(
    cfg: Dict[str, Any],
    query_vector: List[float],
    top_k: int,
    where: Dict[str, str] | None = None,
) -> List[Dict[str, Any]]:
    vectors, chunks = load_index(cfg)
    if len(chunks) == 0:
        return []
    q = np.asarray(query_vector, dtype=np.float32)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return []
    q = q / q_norm

    mask = None
    if where:
        mask = np.ones(len(chunks), dtype=bool)
        for key, value in where.items():
            mask &= np.array([c.get(key) == value for c in chunks], dtype=bool)

    if mask is not None:
        idx = np.where(mask)[0]
        if len(idx) == 0:
            return []
        scores = vectors[idx] @ q
    else:
        idx = np.arange(len(chunks))
        scores = vectors @ q

    k = min(max(int(top_k), 0), len(scores))
    if k == 0:
        return []
    top_local = np.argpartition(-scores, k - 1)[:k]
    top_local = top_local[np.argsort(-scores[top_local])]

    results: List[Dict[str, Any]] = []
    for local_i in top_local:
        chunk = chunks[int(idx[int(local_i)])]
        results.append(
            {
                "chunk_id": chunk["chunk_id"],
                "score": round(float(scores[int(local_i)]), 6),
                "doc_id": chunk.get("doc_id", ""),
                "section_heading": chunk.get("section_heading", ""),
                "source_url": chunk.get("source_url", ""),
                "fetched_at": chunk.get("fetched_at", ""),
                "text": chunk.get("text", ""),
            }
        )
    return results
