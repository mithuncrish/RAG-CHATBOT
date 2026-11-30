"""Embedding stage: turn chunks into vectors and store them explicitly.

Ingestion and retrieval both call get_model()/embed_texts() from this module,
which guarantees they use the same model configuration (FR-4, AC-6).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from .chunker import read_chunks
from .config import ensure_dirs, get_embedding_config
from .schemas import EmbeddingRecord


@lru_cache(maxsize=4)
def get_model(model_name: str, revision: str | None = None):
    """Load and cache the configured SentenceTransformer model."""
    from sentence_transformers import SentenceTransformer

    if revision:
        return SentenceTransformer(model_name, revision=revision)
    return SentenceTransformer(model_name)


def resolve_revision(cfg: Dict[str, Any]) -> str | None:
    """Use the configured revision, else record the resolved Hub revision if possible."""
    embedding_cfg = get_embedding_config(cfg)
    if embedding_cfg["revision"]:
        return embedding_cfg["revision"]
    try:
        from huggingface_hub import model_info

        return model_info(embedding_cfg["model"]).sha
    except Exception:  # offline or private model — revision stays unknown
        return None


def embed_texts(texts: List[str], cfg: Dict[str, Any]) -> List[List[float]]:
    """Encode texts with the shared embedding configuration."""
    if not texts:
        return []
    embedding_cfg = get_embedding_config(cfg)
    model = get_model(embedding_cfg["model"], embedding_cfg["revision"])
    encoded = model.encode(
        texts,
        batch_size=32,
        convert_to_numpy=True,
        normalize_embeddings=embedding_cfg["normalize"],
        show_progress_bar=False,
    )
    return encoded.tolist() if hasattr(encoded, "tolist") else [list(vector) for vector in encoded]


def embed_query(query: str, cfg: Dict[str, Any]) -> List[float]:
    """Embed a user query with exactly the same model as ingestion."""
    return embed_texts([query], cfg)[0]


def run_embedder(cfg: Dict[str, Any]) -> List[EmbeddingRecord]:
    ensure_dirs(cfg)
    chunks = read_chunks(cfg)
    if not chunks:
        raise RuntimeError("No chunks found. Run the chunk stage before embedding.")

    embedding_cfg = get_embedding_config(cfg)
    model = get_model(embedding_cfg["model"], embedding_cfg["revision"])
    dimension_method = getattr(model, "get_embedding_dimension", None) or getattr(
        model, "get_sentence_embedding_dimension"
    )
    dimension = int(dimension_method())
    revision = resolve_revision(cfg)
    vectors = embed_texts([chunk["text"] for chunk in chunks], cfg)
    if len(vectors) != len(chunks):
        raise RuntimeError(f"Embedding count {len(vectors)} does not match chunk count {len(chunks)}")

    records: List[EmbeddingRecord] = [
        {
            "chunk_id": chunk["chunk_id"],
            "embedding_model": embedding_cfg["model"],
            "model_revision": revision,
            "dimension": dimension,
            "vector": vector,
        }
        for chunk, vector in zip(chunks, vectors)
    ]

    output_path = Path(cfg["paths"]["embeddings"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(
        f"[embed] complete: {len(records)} embeddings, dimension {dimension}, "
        f"model {embedding_cfg['model']} -> {output_path}"
    )
    return records


def read_embeddings(cfg: Dict[str, Any]) -> List[EmbeddingRecord]:
    path = Path(cfg["paths"]["embeddings"])
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
