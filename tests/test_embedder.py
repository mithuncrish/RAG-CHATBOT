"""Tests for Phase 5: embedding records and model parity."""

import json
from pathlib import Path

import pytest

from src import chunker, embedder


class FakeEncoded:
    def __init__(self, rows):
        self.rows = rows

    def tolist(self):
        return self.rows


class FakeModel:
    def get_sentence_embedding_dimension(self):
        return 3

    def encode(self, texts, **kwargs):
        return FakeEncoded([[1.0, 0.0, 0.0] for _ in texts])


def make_cfg(tmp_path: Path):
    return {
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
    }


def prepare_chunks(cfg):
    doc = {
        "doc_id": "test-fund",
        "source_url": "https://example.com/fund",
        "fetched_at": "2026-11-28T00:00:00+00:00",
        "title": "Test Fund",
        "sections": [
            {"heading": "Facts", "level": 2,
             "blocks": [{"type": "text", "content": "Expense ratio: 0.98"}]}
        ],
    }
    Path(cfg["paths"]["documents"]).mkdir(parents=True, exist_ok=True)
    (Path(cfg["paths"]["documents"]) / "test-fund.json").write_text(json.dumps(doc), encoding="utf-8")
    chunker.run_chunker(cfg)


def test_embedding_records_match_chunks(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    prepare_chunks(cfg)
    monkeypatch.setattr(embedder, "get_model", lambda *args, **kwargs: FakeModel())

    records = embedder.run_embedder(cfg)
    chunks = chunker.read_chunks(cfg)

    assert len(records) == len(chunks) == 1
    assert records[0]["chunk_id"] == chunks[0]["chunk_id"]
    assert records[0]["embedding_model"] == "fake/model"
    assert records[0]["model_revision"] == "abc123"
    assert records[0]["dimension"] == 3
    assert records[0]["vector"] == [1.0, 0.0, 0.0]
    assert len(embedder.read_embeddings(cfg)) == 1


def test_query_and_chunks_use_same_config(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    calls = []

    class RecordingModel(FakeModel):
        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return super().encode(texts, **kwargs)

    monkeypatch.setattr(embedder, "get_model", lambda *args, **kwargs: RecordingModel())
    embedder.embed_texts(["chunk one"], cfg)
    vector = embedder.embed_query("expense ratio", cfg)

    assert vector == [1.0, 0.0, 0.0]
    assert calls[0][1]["normalize_embeddings"] is True
    assert calls[1][1]["normalize_embeddings"] is True


def test_missing_chunks_raises(tmp_path):
    with pytest.raises(RuntimeError, match="No chunks found"):
        embedder.run_embedder(make_cfg(tmp_path))
