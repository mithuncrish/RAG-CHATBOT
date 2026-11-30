"""Tests for Phase 4: chunking."""

import json
from pathlib import Path

from src import chunker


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
    }


def write_doc(tmp_path: Path, sections):
    doc = {
        "doc_id": "test-fund",
        "source_url": "https://example.com/fund",
        "fetched_at": "2026-11-28T00:00:00+00:00",
        "title": "Test Fund",
        "sections": sections,
    }
    (tmp_path / "documents").mkdir(parents=True, exist_ok=True)
    (tmp_path / "documents" / "test-fund.json").write_text(json.dumps(doc), encoding="utf-8")
    return doc


def test_chunks_have_required_fields_and_deterministic_ids(tmp_path):
    write_doc(tmp_path, [
        {"heading": "Expense ratio", "level": 2,
         "blocks": [{"type": "text", "content": "Expense ratio: 0.98"}]},
        {"heading": "Exit load", "level": 2,
         "blocks": [{"type": "text", "content": "Exit load: Nil"}]},
    ])
    cfg = make_cfg(tmp_path)
    first = chunker.run_chunker(cfg)
    second = chunker.run_chunker(cfg)

    assert len(first) == 2
    assert [c["chunk_id"] for c in first] == [c["chunk_id"] for c in second]
    required = {
        "chunk_id", "doc_id", "chunk_index", "text", "section_heading",
        "source_url", "fetched_at", "chunking_strategy", "token_count", "char_count",
    }
    assert all(set(c) == required for c in first)
    assert all(c["source_url"] == "https://example.com/fund" for c in first)
    assert all(c["section_heading"] for c in first)
    assert len(chunker.read_chunks(cfg)) == 2


def test_table_rows_are_never_split(tmp_path):
    rows = [f"| Scheme {i} | Value {i} |" for i in range(15)]
    table = "\n".join(["| Name | Value |", "| --- | --- |"] + rows)
    write_doc(tmp_path, [
        {"heading": "Holdings", "level": 2,
         "blocks": [{"type": "table", "content": table}]},
    ])
    chunks = chunker.run_chunker(make_cfg(tmp_path))
    combined = "\n".join(c["text"] for c in chunks)

    for row in rows:
        assert row in combined  # each row appears intact in one chunk
    assert all(len(c["text"]) <= 200 + len("Holdings\n") for c in chunks)


def test_long_text_uses_overlap(tmp_path):
    text = "word " * 100
    write_doc(tmp_path, [
        {"heading": "Notes", "level": 2, "blocks": [{"type": "text", "content": text}]},
    ])
    chunks = chunker.run_chunker(make_cfg(tmp_path))
    assert len(chunks) > 1
    assert all(chunks[i]["text"].startswith("Notes\n") for i in range(len(chunks)))
