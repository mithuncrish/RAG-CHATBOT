"""Load the five approved pages into raw artifacts.

Strict scope rule: this module requests ONLY the URLs listed in config.yaml.
It never extracts, parses, or requests links found inside a fetched page, and
it does not follow HTTP redirects to any other URL.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import urlsplit

import requests
from bs4 import BeautifulSoup

from .config import ensure_dirs
from .schemas import RawPageArtifact


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def doc_id_from_url(url: str) -> str:
    """Stable, filesystem-safe document ID derived from an approved URL."""
    parts = [part for part in urlsplit(url).path.split("/") if part]
    if len(parts) >= 2 and parts[-2] == "amc":
        slug = f"amc-{parts[-1]}"
    else:
        slug = parts[-1] if parts else "document"
    return "".join(ch.lower() if ch.isalnum() or ch == "-" else "-" for ch in slug)


def scrape_page(url: str, fetch_cfg: Dict[str, Any], allowed_urls: set[str]) -> RawPageArtifact:
    """Fetch one approved URL. Never follow redirects or links found in the page."""
    if url not in allowed_urls:
        raise ValueError(f"Refusing to fetch URL outside the approved list: {url}")

    fetched_at = utc_now()
    artifact: RawPageArtifact = {
        "doc_id": doc_id_from_url(url),
        "source_url": url,
        "fetched_at": fetched_at,
        "http_status": None,
        "content_hash": "",
        "page_title": "",
        "raw_html": "",
        "fetch_error": None,
    }

    timeout = fetch_cfg.get("timeout_seconds", 20)
    retries = fetch_cfg.get("retries", 2)
    headers = {"User-Agent": fetch_cfg.get("user_agent", "HDFC-FAQ-RAG-Demo/1.0")}

    last_error: str | None = None
    response: requests.Response | None = None
    for attempt in range(retries + 1):
        try:
            response = requests.get(
                url,
                timeout=timeout,
                headers=headers,
                allow_redirects=False,  # strict scope: never leave the given URL
            )
            last_error = None
            break
        except requests.RequestException as exc:
            last_error = f"Request failed (attempt {attempt + 1}/{retries + 1}): {exc}"
            response = None

    if response is None:
        artifact["fetch_error"] = last_error or "Request failed"
        return artifact

    artifact["http_status"] = response.status_code

    if 300 <= response.status_code < 400:
        artifact["fetch_error"] = (
            f"Redirect not followed (status {response.status_code}); "
            "only the configured URL is in scope"
        )
        return artifact
    if response.status_code >= 400:
        artifact["fetch_error"] = f"HTTP status {response.status_code}"
        return artifact

    html = response.text
    artifact["raw_html"] = html
    artifact["content_hash"] = hashlib.sha256(html.encode("utf-8")).hexdigest()
    try:
        title_tag = BeautifulSoup(html, "lxml").find("title")
        artifact["page_title"] = title_tag.get_text(strip=True) if title_tag else ""
    except Exception as exc:  # title extraction is best-effort
        artifact["page_title"] = ""
        artifact["fetch_error"] = f"Title extraction failed: {exc}"
    return artifact


def run_loader(cfg: Dict[str, Any]) -> List[RawPageArtifact]:
    """Fetch all configured URLs and write one raw artifact per page."""
    ensure_dirs(cfg)
    raw_dir = Path(cfg["paths"]["raw_pages"])
    allowed_urls = set(cfg["sources"]["urls"])
    artifacts: List[RawPageArtifact] = []

    for url in cfg["sources"]["urls"]:
        artifact = scrape_page(url, cfg["fetching"], allowed_urls)
        out_path = raw_dir / f"{artifact['doc_id']}.json"
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(artifact, handle, ensure_ascii=False, indent=2)

        status = artifact["http_status"] if artifact["fetch_error"] is None else "FAILED"
        print(f"[load] {artifact['doc_id']}: {status} -> {out_path}")
        if artifact["fetch_error"]:
            print(f"        {artifact['fetch_error']}")
        artifacts.append(artifact)

    ok = sum(1 for item in artifacts if item["fetch_error"] is None)
    print(f"[load] complete: {ok}/{len(artifacts)} pages loaded successfully")
    return artifacts


def read_raw_pages(cfg: Dict[str, Any]) -> List[RawPageArtifact]:
    """Read successfully loaded raw artifacts for the next stage."""
    raw_dir = Path(cfg["paths"]["raw_pages"])
    pages: List[RawPageArtifact] = []
    for path in sorted(raw_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            artifact: RawPageArtifact = json.load(handle)
        if artifact.get("fetch_error") is None and artifact.get("raw_html"):
            pages.append(artifact)
    return pages
