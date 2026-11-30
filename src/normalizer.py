"""Load scraped pages from disk and normalize them into structured sections.

This stage performs no network access. It reads the raw artifacts written by
loader.py, cleans the HTML, and preserves headings and tables so scheme facts
survive chunking.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List

from bs4 import BeautifulSoup

from .config import ensure_dirs
from .schemas import Block, DocumentSection, NormalizedDocument, RawPageArtifact

_DROP_TAGS = ("script", "style", "noscript", "nav", "footer", "header", "svg", "form", "button")
_HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_CONTENT_TAGS = _HEADINGS | {"p", "li", "table"}


def clean_text(text: str) -> str:
    """Collapse whitespace without changing the meaning of the fact."""
    return re.sub(r"\s+", " ", text).strip()


def load_raw_documents(cfg: Dict[str, Any]) -> List[RawPageArtifact]:
    """Load the saved raw page artifacts; skip pages that failed to fetch."""
    raw_dir = Path(cfg["paths"]["raw_pages"])
    documents: List[RawPageArtifact] = []
    for path in sorted(raw_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            artifact: RawPageArtifact = json.load(handle)
        if artifact.get("fetch_error") or not artifact.get("raw_html"):
            print(f"[normalize] skipping failed page: {path.name}")
            continue
        documents.append(artifact)
    return documents


def table_to_markdown(table: Any) -> str:
    """Serialize a table into pipe rows; each source row stays on one line."""
    rows: List[List[str]] = []
    for tr in table.find_all("tr"):
        cells = tr.find_all(["th", "td"])
        values = [clean_text(cell.get_text(" ", strip=True)).replace("|", "\\|") for cell in cells]
        if any(values):
            rows.append(values)
    if not rows:
        return ""

    width = max(len(row) for row in rows)
    pad = lambda row: row + [""] * (width - len(row))
    lines = ["| " + " | ".join(pad(rows[0])) + " |", "| " + " | ".join(["---"] * width) + " |"]
    lines.extend("| " + " | ".join(pad(row)) + " |" for row in rows[1:])
    return "\n".join(lines)


_FACT_LABELS = {
    "expense_ratio": "Expense ratio",
    "exit_load": "Exit load",
    "min_sip_investment": "Minimum SIP investment",
    "min_investment": "Minimum investment",
    "benchmark": "Benchmark",
    "risk": "Risk level",
}


def extract_embedded_facts(soup: BeautifulSoup) -> List[str]:
    """Read only approved factual fields from the page's embedded JSON payload.

    Groww renders scheme values inside __NEXT_DATA__ rather than visible text.
    Returns and performance figures are deliberately excluded.
    """
    tag = soup.find("script", id="__NEXT_DATA__")
    if not tag or not tag.string:
        return []
    try:
        payload = json.loads(tag.string)
    except (json.JSONDecodeError, TypeError):
        return []

    found: Dict[str, Any] = {}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key in _FACT_LABELS and key not in found and isinstance(value, (str, int, float)):
                    found[key] = value
                if key == "lock_in" and key not in found and isinstance(value, dict):
                    parts = [
                        f"{value[unit]} {unit}"
                        for unit in ("years", "months", "days")
                        if value.get(unit)
                    ]
                    found[key] = ", ".join(parts) if parts else None
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(payload)
    lines = [
        f"{label}: {str(found[key]).strip()}"
        for key, label in _FACT_LABELS.items()
        if key in found and str(found[key]).strip()
    ]
    if found.get("lock_in"):
        lines.append(f"Lock-in period: {found['lock_in']}")
    return lines


def normalize_html(artifact: RawPageArtifact) -> NormalizedDocument:
    """Convert one raw page into ordered sections of text/table blocks."""
    soup = BeautifulSoup(artifact["raw_html"], "lxml")
    embedded_facts = extract_embedded_facts(soup)
    for tag in soup.find_all(_DROP_TAGS):
        tag.decompose()

    sections: List[DocumentSection] = [
        {"heading": "Overview", "level": 1, "blocks": []}
    ]
    if embedded_facts:
        sections.append(
            {
                "heading": "Key scheme facts",
                "level": 2,
                "blocks": [{"type": "text", "content": line} for line in embedded_facts],
            }
        )
    seen: set[str] = set()

    for element in soup.find_all(_CONTENT_TAGS):
        # Content inside a table is already captured as a single table block.
        if element.find_parent("table") is not None:
            continue

        if element.name in _HEADINGS:
            heading = clean_text(element.get_text(" ", strip=True))
            if not heading:
                continue
            sections.append(
                {"heading": heading, "level": int(element.name[1]), "blocks": []}
            )
            continue

        if element.name == "table":
            markdown = table_to_markdown(element)
            block: Block = {"type": "table", "content": markdown}
        else:
            content = clean_text(element.get_text(" ", strip=True))
            block = {"type": "text", "content": content}

        if not block["content"]:
            continue
        key = f"{block['type']}:{block['content']}"
        if key in seen:  # skip repeated boilerplate/duplicate lines
            continue
        seen.add(key)
        sections[-1]["blocks"].append(block)

    # Keep named headings even when they have no body blocks; drop the empty default.
    sections = [
        section for section in sections
        if section["blocks"] or section["heading"] != "Overview"
    ]
    return {
        "doc_id": artifact["doc_id"],
        "source_url": artifact["source_url"],
        "fetched_at": artifact["fetched_at"],
        "title": artifact["page_title"],
        "sections": sections,
    }


def run_normalizer(cfg: Dict[str, Any]) -> List[NormalizedDocument]:
    """Load raw pages from disk and write one normalized document per page."""
    ensure_dirs(cfg)
    out_dir = Path(cfg["paths"]["documents"])
    results: List[NormalizedDocument] = []

    for artifact in load_raw_documents(cfg):
        document = normalize_html(artifact)
        out_path = out_dir / f"{artifact['doc_id']}.json"
        with out_path.open("w", encoding="utf-8") as handle:
            json.dump(document, handle, ensure_ascii=False, indent=2)
        block_count = sum(len(section["blocks"]) for section in document["sections"])
        print(
            f"[normalize] {document['doc_id']}: "
            f"{len(document['sections'])} sections, {block_count} blocks -> {out_path}"
        )
        results.append(document)

    print(f"[normalize] complete: {len(results)} documents written")
    return results
