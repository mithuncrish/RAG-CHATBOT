"""Tests for Phase 3: loading saved pages and preserving structure."""

import json
from pathlib import Path

from src import normalizer
from src.loader import doc_id_from_url


def make_raw(url, html, error=None):
    return {
        "doc_id": doc_id_from_url(url),
        "source_url": url,
        "fetched_at": "2026-11-28T00:00:00+00:00",
        "http_status": 200,
        "content_hash": "abc",
        "page_title": "Test Page",
        "raw_html": html,
        "fetch_error": error,
    }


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
        }
    }


def test_headings_and_table_are_preserved(tmp_path):
    url = "https://example.com/fund"
    html = """
    <html><head><title>Fund</title>
    <script id="__NEXT_DATA__" type="application/json">
    {"props":{"expense_ratio":"0.98","exit_load":"Nil","lock_in":{"years":3,"months":0,"days":0},"return3y":12}}
    </script></head>
    <body><nav>menu</nav><h1>HDFC Fund</h1>
    <h2>Expense Ratio</h2><p>1.05% as on date</p>
    <h2>Charges</h2>
    <table><tr><th>Head</th><th>Value</th></tr>
    <tr><td>Exit load</td><td>1%</td></tr></table></body></html>
    """
    raw_dir = tmp_path / "raw_pages"
    raw_dir.mkdir()
    (raw_dir / "fund.json").write_text(json.dumps(make_raw(url, html)), encoding="utf-8")

    docs = normalizer.run_normalizer(make_cfg(tmp_path))

    assert len(docs) == 1
    doc = docs[0]
    headings = [section["heading"] for section in doc["sections"]]
    assert "HDFC Fund" in headings
    assert "Expense Ratio" in headings
    assert "Key scheme facts" in headings
    all_text = "\n".join(block["content"] for section in doc["sections"] for block in section["blocks"])
    assert "Expense ratio: 0.98" in all_text
    assert "Lock-in period: 3 years" in all_text
    assert "return3y" not in all_text  # performance figures stay out of the corpus
    assert any(block["type"] == "table" and "| Exit load | 1% |" in block["content"]
               for section in doc["sections"] for block in section["blocks"])
    assert all("bad()" not in block["content"] for section in doc["sections"] for block in section["blocks"])
    assert (tmp_path / "documents" / "fund.json").exists()


def test_failed_page_is_skipped(tmp_path):
    raw_dir = tmp_path / "raw_pages"
    raw_dir.mkdir()
    (raw_dir / "bad.json").write_text(
        json.dumps(make_raw("https://example.com/bad", "", "HTTP 403")), encoding="utf-8"
    )
    assert normalizer.run_normalizer(make_cfg(tmp_path)) == []
