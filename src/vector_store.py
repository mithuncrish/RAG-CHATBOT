"""ChromaDB indexing stage with clean rebuild and build manifest.

Every build deletes and recreates the configured collection, so stale chunks
from a previous build can never be mixed with new ones.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List

from .chunker import read_chunks
from .config import ensure_dirs, get_embedding_config
from .embedder import read_embeddings


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@lru_cache(maxsize=4)
def _persistent_client(path: str):
    """One client per DB path, reused by ingestion, retrieval, and the UI."""
    import chromadb
    from chromadb.config import Settings

    return chromadb.PersistentClient(
        path=path,
        settings=Settings(anonymized_telemetry=False),
    )


def get_client(cfg: Dict[str, Any]):
    return _persistent_client(cfg["paths"]["chroma_db"])


def clear_client_cache() -> None:
    """Drop cached clients after a clean rebuild so no stale handle is reused."""
    _persistent_client.cache_clear()


def rebuild_collection(cfg: Dict[str, Any]):
    """Delete the configured collection if present, then create it fresh."""
    client = get_client(cfg)
    name = cfg["vector_db"]["collection_name"]
    try:
        client.get_collection(name)
        client.delete_collection(name)
        print(f"[index] deleted stale collection: {name}")
    except Exception:
        pass  # collection did not exist yet
    embedding_cfg = get_embedding_config(cfg)
    collection = client.create_collection(
        name=name,
        metadata={"hnsw:space": "cosine", "embedding_model": embedding_cfg["model"]},
    )
    print(f"[index] created collection: {name}")
    return collection


def upsert_vectors(cfg: Dict[str, Any], collection) -> int:
    """Add chunk text, vectors, and metadata to the fresh collection."""
    chunks = read_chunks(cfg)
    embeddings = read_embeddings(cfg)
    if not chunks or not embeddings:
        raise RuntimeError("Chunks or embeddings missing. Run the chunk and embed stages first.")

    vectors_by_id = {record["chunk_id"]: record["vector"] for record in embeddings}
    missing = [chunk["chunk_id"] for chunk in chunks if chunk["chunk_id"] not in vectors_by_id]
    if missing:
        raise RuntimeError(f"{len(missing)} chunks have no embedding; cannot index safely")

    ids, documents, vectors, metadatas = [], [], [], []
    for chunk in chunks:
        ids.append(chunk["chunk_id"])
        documents.append(chunk["text"])
        vectors.append(vectors_by_id[chunk["chunk_id"]])
        metadatas.append(
            {
                "doc_id": chunk["doc_id"],
                "chunk_index": chunk["chunk_index"],
                "section_heading": chunk["section_heading"],
                "source_url": chunk["source_url"],
                "fetched_at": chunk["fetched_at"],
                "chunking_strategy": chunk["chunking_strategy"],
            }
        )

    batch_size = 256
    for start in range(0, len(ids), batch_size):
        end = start + batch_size
        collection.add(
            ids=ids[start:end],
            embeddings=vectors[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )
    return len(ids)


def collect_source_info(cfg: Dict[str, Any]) -> List[Dict[str, str]]:
    raw_dir = Path(cfg["paths"]["raw_pages"])
    sources: List[Dict[str, str]] = []
    for path in sorted(raw_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            artifact = json.load(handle)
        sources.append(
            {
                "source_url": artifact.get("source_url", ""),
                "fetched_at": artifact.get("fetched_at", ""),
                "content_hash": artifact.get("content_hash", ""),
                "fetch_error": artifact.get("fetch_error"),
            }
        )
    return sources


def write_manifest(cfg: Dict[str, Any], indexed_count: int, revision: str | None, dimension: int) -> Dict[str, Any]:
    embedding_cfg = get_embedding_config(cfg)
    sources = collect_source_info(cfg)
    manifest: Dict[str, Any] = {
        "build_timestamp": utc_now(),
        "source_urls": cfg["sources"]["urls"],
        "sources": sources,
        "chunking_config": cfg["chunking"],
        "embedding_model": embedding_cfg["model"],
        "model_revision": revision,
        "dimension": dimension,
        "collection_name": cfg["vector_db"]["collection_name"],
        "document_count": len(sources),
        "chunk_count": len(read_chunks(cfg)),
        "embedding_count": len(read_embeddings(cfg)),
        "indexed_count": indexed_count,
    }
    manifest_path = Path(cfg["paths"]["build_manifest"])
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    print(f"[index] manifest written: {manifest_path}")
    return manifest


def get_collection_stats(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Small summary used by the UI inspector."""
    client = get_client(cfg)
    try:
        collection = client.get_collection(cfg["vector_db"]["collection_name"])
        return {
            "collection_name": collection.name,
            "count": collection.count(),
            "metadata": collection.metadata or {},
        }
    except Exception as exc:
        return {"collection_name": cfg["vector_db"]["collection_name"], "error": str(exc)}


def run_vector_store(cfg: Dict[str, Any]) -> Dict[str, Any]:
    ensure_dirs(cfg)
    collection = rebuild_collection(cfg)
    indexed_count = upsert_vectors(cfg, collection)

    embedding_records = read_embeddings(cfg)
    dimension = embedding_records[0]["dimension"] if embedding_records else 0
    revision = embedding_records[0]["model_revision"] if embedding_records else None
    manifest = write_manifest(cfg, indexed_count, revision, dimension)

    print(
        f"[index] complete: {indexed_count} vectors in "
        f"'{cfg['vector_db']['collection_name']}'"
    )
    return manifest
