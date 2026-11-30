"""Guard tests for Phase 2: only the configured URLs may be requested."""

from pathlib import Path

import pytest
import requests

from src import loader


def make_cfg(tmp_path: Path, urls):
    return {
        "sources": {"urls": urls},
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
        "fetching": {"timeout_seconds": 5, "retries": 0, "user_agent": "test"},
    }


class FakeResponse:
    status_code = 200
    text = "<html><head><title>Test page</title></head><body><a href='/internal'>link</a></body></html>"


def test_only_configured_urls_are_requested(monkeypatch, tmp_path):
    urls = ["https://example.com/one", "https://example.com/two"]
    cfg = make_cfg(tmp_path, urls)
    calls = []

    def fake_get(url, **kwargs):
        calls.append((url, kwargs))
        return FakeResponse()

    monkeypatch.setattr(loader.requests, "get", fake_get)

    artifacts = loader.run_loader(cfg)

    assert [url for url, _ in calls] == urls  # no internal href was requested
    assert all(kwargs["allow_redirects"] is False for _, kwargs in calls)
    assert len(artifacts) == 2
    assert len(list((tmp_path / "raw_pages").glob("*.json"))) == 2
    assert all(item["fetch_error"] is None for item in artifacts)


def test_unapproved_url_is_rejected(monkeypatch, tmp_path):
    cfg = make_cfg(tmp_path, ["https://example.com/one"])
    with pytest.raises(ValueError, match="outside the approved list"):
        loader.scrape_page("https://other-site.com/internal", cfg["fetching"], set(cfg["sources"]["urls"]))


def test_failed_fetch_is_recorded_not_silent(monkeypatch, tmp_path):
    urls = ["https://example.com/one"]
    cfg = make_cfg(tmp_path, urls)

    def fail_get(url, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(loader.requests, "get", fail_get)
    artifacts = loader.run_loader(cfg)

    assert artifacts[0]["fetch_error"] is not None
    assert (tmp_path / "raw_pages" / "one.json").exists()
