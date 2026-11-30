"""Generation tests for step 7: grounding, validation retry, fallback, and traces."""

import json
from pathlib import Path

import pytest

from src import generator


URL = "https://example.com/hdfc-large-cap-fund-direct-growth"
GOOD_ANSWER = (
    "Expense ratio: 0.98. Exit load: Nil.\n\n"
    f"Source: {URL}\n"
    "Last updated from sources: 2026-11-28"
)


def make_cfg(tmp_path: Path):
    return {
        "sources": {"urls": [URL, "https://example.com/hdfc-mid-cap-fund-direct-growth"]},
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
        "retrieval": {"top_k": 5, "min_similarity": 0.35},
        "vector_db": {"type": "chroma", "collection_name": "hdfc_faq"},
        "llm": {
            "provider": "groq",
            "prompt_template_version": "v1",
            "refusal_link": URL,
        },
    }


def selected_chunks():
    return [
        {
            "chunk_id": "abc123",
            "doc_id": "hdfc-large-cap-fund-direct-growth",
            "score": 0.8,
            "source_url": URL,
            "section_heading": "Key scheme facts",
            "fetched_at": "2026-11-27T00:00:00+00:00",
            "text": "Expense ratio: 0.98",
        },
        {
            "chunk_id": "def456",
            "doc_id": "hdfc-large-cap-fund-direct-growth",
            "score": 0.7,
            "source_url": URL,
            "section_heading": "Key scheme facts",
            "fetched_at": "2026-11-28T00:00:00+00:00",
            "text": "Exit load: Nil",
        },
    ]


def retrieval_trace(query="What is the expense ratio?", selected=None, status="ok"):
    chunks = selected_chunks() if selected is None else selected
    return {
        "trace_id": "trace123",
        "timestamp": "2026-11-29T00:00:00+00:00",
        "query": query,
        "filter_used": {"doc_id": "hdfc-large-cap-fund-direct-growth"},
        "candidates": chunks,
        "selected": chunks,
        "found": bool(chunks),
        "status": status,
        "rejection": None,
        "intent": None,
    }


def install_llm_fakes(monkeypatch, answers):
    monkeypatch.setattr(
        generator, "get_llm_config",
        lambda cfg: {"provider": "groq", "model": "fake-model", "api_key": "fake", "refusal_link": URL},
    )
    calls = []

    def fake_call(cfg, prompt, llm_cfg=None):
        calls.append(prompt)
        return answers[min(len(calls) - 1, len(answers) - 1)]

    monkeypatch.setattr(generator, "_call_llm", fake_call)
    return calls


def test_valid_answer_is_traced_with_one_citation_and_freshness(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    monkeypatch.setattr(generator, "retrieve", lambda cfg, query, trace_id=None: retrieval_trace(query))
    calls = install_llm_fakes(monkeypatch, [GOOD_ANSWER])

    result = generator.answer_query(cfg, "What is the expense ratio?")

    assert result["status"] == "ok"
    assert result["answer"] == GOOD_ANSWER
    assert result["validation_passed"] is True
    assert result["freshness_date"] == "2026-11-28"  # newest selected fetched_at
    assert result["citation_url"] == URL
    assert len(calls) == 1
    assert URL in calls[0] and "2026-11-28" in calls[0]
    assert "Should I buy" not in calls[0]

    trace = json.loads((Path(cfg["paths"]["answer_traces"]) / "trace123.json").read_text(encoding="utf-8"))
    assert trace["trace_id"] == "trace123"
    assert trace["model"] == "fake-model"
    assert trace["prompt_template_version"] == "v1"
    assert trace["selected_chunk_ids"] == ["abc123", "def456"]
    assert trace["citation_url"] == URL
    assert trace["freshness_date"] == "2026-11-28"
    assert trace["validation_passed"] is True


def test_failed_validation_retries_once_with_stricter_prompt(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    monkeypatch.setattr(generator, "retrieve", lambda cfg, query, trace_id=None: retrieval_trace(query))
    too_long = GOOD_ANSWER.replace(
        "Expense ratio: 0.98. Exit load: Nil.",
        "One. Two. Three. Four.",
    )
    calls = install_llm_fakes(monkeypatch, [too_long, GOOD_ANSWER])

    result = generator.answer_query(cfg, "What is the expense ratio?")

    assert len(calls) == 2
    assert "STRICT MODE" in calls[1]
    assert result["answer"] == GOOD_ANSWER
    assert result["validation_passed"] is True
    trace = json.loads((Path(cfg["paths"]["answer_traces"]) / "trace123.json").read_text(encoding="utf-8"))
    assert trace["prompt_template_version"] == "v1_strict"


def test_two_failed_answers_fall_back_to_safe_response(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    monkeypatch.setattr(generator, "retrieve", lambda cfg, query, trace_id=None: retrieval_trace(query))
    bad = GOOD_ANSWER.replace("Exit load: Nil.", "This is the best fund.")
    calls = install_llm_fakes(monkeypatch, [bad, bad])

    result = generator.answer_query(cfg, "What is the expense ratio?")

    assert len(calls) == 2
    assert result["used_fallback"] is True
    assert result["validation_passed"] is False
    assert "not found in approved sources" in result["answer"]
    assert result["answer"].count("https://") == 1
    assert result["freshness_date"] == "2026-11-28"


def test_not_found_trace_skips_llm(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)
    trace = retrieval_trace(selected=[])
    monkeypatch.setattr(generator, "retrieve", lambda cfg, query, trace_id=None: trace)

    def forbidden(*args, **kwargs):
        raise AssertionError("LLM must not be called without evidence")

    monkeypatch.setattr(generator, "_call_llm", forbidden)
    result = generator.answer_query(cfg, "Who is the fund manager born in 1990?")

    assert result["status"] == "not_found"
    assert "not found in approved sources" in result["answer"]
    assert result["answer"].count("https://") == 1


def test_pii_and_advice_never_reach_llm(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("LLM must not be called for guardrail rejections")

    monkeypatch.setattr(generator, "_call_llm", forbidden)
    monkeypatch.setattr(generator, "get_llm_config", forbidden)

    pii = retrieval_trace(query="[REDACTED:EMAIL]", status="pii")
    pii["selected"] = []
    pii["rejection"] = "I can't process questions that may contain personal information."
    monkeypatch.setattr(generator, "retrieve", lambda cfg, query, trace_id=None: pii)
    result = generator.answer_query(cfg, "test@example.com")
    assert result["status"] == "rejected"
    assert "test@example.com" not in json.dumps(result)

    advice = retrieval_trace(query="Should I buy this fund?", status="intent")
    advice["selected"] = []
    advice["rejection"] = "I can only provide factual information. " + URL
    monkeypatch.setattr(generator, "retrieve", lambda cfg, query, trace_id=None: advice)
    result = generator.answer_query(cfg, "Should I buy this fund?")
    assert result["status"] == "rejected"
    assert result["citation_url"] == URL
