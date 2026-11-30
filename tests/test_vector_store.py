"""Tests for Phase 6: clean rebuild, persisted metadata, and manifest."""

import json
from pathlib import Path

from src import vector_store


class FakeCollection:
    def __init__(self, name, metadata):
        self.name = name
        self.metadata = metadata
        self.records = []

    def add(self, ids, embeddings, documents, metadatas):
        for chunk_id, vector, document, metadata in zip(ids, embeddings, documents, metadatas):
            self.records.append({
                "id": chunk_id, "vector": vector,
                "document": document, "metadata": metadata,
            })

    def count(self):
        return len(self.records)

    def get(self):
        return self.records


class FakeClient:
    def __init__(self):
        self.collections = {}

    def get_collection(self, name):
        if name not in self.collections:
            raise KeyError(name)
        return self.collections[name]

    def delete_collection(self, name):
        self.collections.pop(name, None)

    def create_collection(self, name, metadata=None):
        collection = FakeCollection(name, metadata or {})
        self.collections[name] = collection
        return collection


def make_cfg(tmp_path: Path):
    return {
        "sources": {"urls": ["https://example.com/one"]},
        "paths": {
            "raw_pages": str(tmp_path / "raw_pages"),
            "documents": str(tmp_path / "documents"),
            "chunks": str(tmp_path / "chunks.jsonl"),
            "embeddings": str(tmp_path / "embeddings.jsonl"),
            "chroma_db": str(tmp_path / "chroma_db"),
            "build_manifest": str(tmp_path / "manifest.json"),
            "retrieval_traces": str(tmp_path / "retrieval_traces"),
            "answer_traces": str(tmp_path / "answer_traces"),
        },
        "chunking": {"strategy": "heading_aware", "max_chars": 200, "overlap_chars": 30},
        "embedding": {"model": "fake/model", "revision": "abc123", "normalize": True},
        "vector_db": {"type": "chroma", "collection_name": "hdfc_faq"},
    }


def prepare_artifacts(cfg, tmp_path, ids):
    raw_dir = Path(cfg["paths"]["raw_pages"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / "one.json").write_text(json.dumps({
        "source_url": "https://example.com/one",
        "fetched_at": "2026-11-28T00:00:00+00:00",
        "content_hash": "hash1", "fetch_error": None,
    }), encoding="utf-8")

    chunks, embeddings = [], []
    for index, chunk_id in enumerate(ids):
        chunks.append({
            "chunk_id": chunk_id, "doc_id": "one", "chunk_index": index,
            "text": f"Expense ratio fact {index}", "section_heading": "Facts",
            "source_url": "https://example.com/one",
            "fetched_at": "2026-11-28T00:00:00+00:00",
            "chunking_strategy": "heading_aware", "token_count": 3, "char_count": 22,
        })
        embeddings.append({
            "chunk_id": chunk_id, "embedding_model": "fake/model",
            "model_revision": "abc123", "dimension": 3, "vector": [1.0, 0.0, 0.0],
        })
    for path, records in ((cfg["paths"]["chunks"], chunks), (cfg["paths"]["embeddings"], embeddings)):
        with Path(path).open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")


def test_index_builds_manifest_and_persists_metadata(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    prepare_artifacts(cfg, tmp_path, ["a", "b"])
    fake_client = FakeClient()
    monkeypatch.setattr(vector_store, "get_client", lambda cfg: fake_client)

    manifest = vector_store.run_vector_store(cfg)

    collection = fake_client.collections["hdfc_faq"]
    assert collection.count() == 2
    assert {record["id"] for record in collection.records} == {"a", "b"}
    assert all(record["metadata"]["source_url"] == "https://example.com/one" for record in collection.records)
    assert manifest["indexed_count"] == 2
    assert manifest["collection_name"] == "hdfc_faq"
    assert manifest["embedding_model"] == "fake/model"
    for key in ("build_timestamp", "source_urls", "sources", "chunking_config", "model_revision", "dimension"):
        assert key in manifest
    assert Path(cfg["paths"]["build_manifest"]).exists()


def test_rebuild_removes_stale_chunks(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    prepare_artifacts(cfg, tmp_path, ["new1"])
    fake_client = FakeClient()
    fake_client.create_collection("hdfc_faq", {})
    fake_client.collections["hdfc_faq"].records.append({"id": "old-stale"})
    monkeypatch.setattr(vector_store, "get_client", lambda cfg: fake_client)

    vector_store.run_vector_store(cfg)

    assert {record["id"] for record in fake_client.collections["hdfc_faq"].records} == {"new1"}
