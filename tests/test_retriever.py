"""Retrieval tests for step 7: scheme filters, threshold, traces, and guardrails."""

import json
from pathlib import Path

import pytest

from src import retriever
import src.vector_store as vector_store


def make_cfg(tmp_path: Path):
    return {
        "sources": {
            "urls": [
                "https://example.com/hdfc-large-cap-fund-direct-growth",
                "https://example.com/hdfc-mid-cap-fund-direct-growth",
                "https://example.com/hdfc-elss-tax-saver-fund-direct-plan-growth",
            ]
        },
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
        "retrieval": {
            "top_k": 3,
            "min_similarity": 0.35,
            "metadata_filter_fields": ["doc_id", "source_url", "section_heading"],
        },
        "vector_db": {"type": "chroma", "collection_name": "hdfc_faq"},
        "llm": {"refusal_link": "https://example.com/hdfc-large-cap-fund-direct-growth"},
    }


def make_records():
    specs = (
        ("large", "hdfc-large-cap-fund-direct-growth", [1.0, 0.0, 0.0]),
        ("mid", "hdfc-mid-cap-fund-direct-growth", [0.0, 1.0, 0.0]),
        ("elss", "hdfc-elss-tax-saver-fund-direct-plan-growth", [0.0, 0.0, 1.0]),
    )
    return [
        {
            "id": chunk_id,
            "vector": vector,
            "document": f"Expense ratio fact for {chunk_id}",
            "metadata": {
                "doc_id": doc_id,
                "source_url": f"https://example.com/{doc_id}",
                "section_heading": "Key scheme facts",
                "fetched_at": "2026-11-28T00:00:00+00:00",
            },
        }
        for chunk_id, doc_id, vector in specs
    ]


class FakeCollection:
    def __init__(self, records):
        self.records = records

    def query(self, query_embeddings, n_results, include, where=None):
        vector = query_embeddings[0]
        scored = []
        for record in self.records:
            if where and any(record["metadata"].get(k) != v for k, v in where.items()):
                continue
            similarity = sum(a * b for a, b in zip(vector, record["vector"]))
            scored.append((1.0 - similarity, record))
        scored.sort(key=lambda item: item[0])
        top = scored[:n_results]
        return {
            "ids": [[item[1]["id"] for item in top]],
            "distances": [[item[0] for item in top]],
            "metadatas": [[item[1]["metadata"] for item in top]],
            "documents": [[item[1]["document"] for item in top]],
        }


class FakeClient:
    def __init__(self, records):
        self.collection = FakeCollection(records)

    def get_collection(self, name):
        return self.collection


def install_fakes(monkeypatch, cfg, records, vector):
    client = FakeClient(records)
    monkeypatch.setattr(vector_store, "get_client", lambda cfg: client)

    import src.query_embedder as query_embedder

    monkeypatch.setattr(query_embedder, "embed_query", lambda query, cfg: vector)


def test_scheme_filter_and_similarity_threshold_are_applied(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    install_fakes(monkeypatch, cfg, make_records(), [1.0, 0.0, 0.0])

    query = "What is the expense ratio of HDFC Large Cap Fund Direct Growth?"
    trace = retriever.retrieve(cfg, query)

    assert trace["filter_used"] == {"doc_id": "hdfc-large-cap-fund-direct-growth"}
    assert trace["found"] is True
    assert [candidate["chunk_id"] for candidate in trace["candidates"]] == ["large"]
    assert [chunk["chunk_id"] for chunk in trace["selected"]] == ["large"]
    assert trace["selected"][0]["score"] >= cfg["retrieval"]["min_similarity"]
    assert trace["query"] == query

    path = Path(cfg["paths"]["retrieval_traces"]) / f"{trace['trace_id']}.json"
    assert path.exists()
    assert json.loads(path.read_text(encoding="utf-8"))["selected"][0]["source_url"].startswith(
        "https://example.com/"
    )


def test_candidates_below_threshold_are_dropped(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    install_fakes(monkeypatch, cfg, make_records(), [0.0, 0.0, 0.0])

    trace = retriever.retrieve(cfg, "What is the benchmark?")
    assert trace["filter_used"] == {}
    assert len(trace["candidates"]) == 3
    assert trace["selected"] == []
    assert trace["found"] is False


def test_pii_and_advice_are_rejected_before_embedding(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    install_fakes(monkeypatch, cfg, make_records(), [1.0, 0.0, 0.0])

    def forbidden_embed(query, cfg):
        raise AssertionError("guardrail rejection must happen before embedding")

    import src.query_embedder as query_embedder

    monkeypatch.setattr(query_embedder, "embed_query", forbidden_embed)

    pii_trace = retriever.retrieve(cfg, "Contact me at test@example.com about expense ratio")
    assert pii_trace["status"] == "pii"
    assert "test@example.com" not in pii_trace["query"]
    assert "[REDACTED:EMAIL]" in pii_trace["query"]
    assert pii_trace["found"] is False

    advice_trace = retriever.retrieve(cfg, "Should I buy this fund?")
    assert advice_trace["status"] == "intent"
    assert advice_trace["intent"] == "advice"
    assert advice_trace["found"] is False
    assert "https://example.com/hdfc-large-cap-fund-direct-growth" in advice_trace["rejection"]

    for trace in (pii_trace, advice_trace):
        raw = (Path(cfg["paths"]["retrieval_traces"]) / f"{trace['trace_id']}.json").read_text(
            encoding="utf-8"
        )
        assert "test@example.com" not in raw


def test_scheme_alias_from_config_wins(tmp_path):
    cfg = make_cfg(tmp_path)
    cfg["retrieval"]["scheme_aliases"] = {
        "hdfc-elss-tax-saver-fund-direct-plan-growth": ["tax saver"]
    }
    assert retriever.detect_scheme_doc_id("What is the lock-in for Tax Saver?", cfg) == (
        "hdfc-elss-tax-saver-fund-direct-plan-growth"
    )
    assert retriever.detect_scheme_doc_id("Tell me about the AMC overview", cfg) is None
