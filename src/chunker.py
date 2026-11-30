"""Heading-aware chunking of normalized documents.

Chunks are cut on section and table boundaries first. Long text is split by
size with overlap, and wide tables are split between complete rows only.
Every chunk keeps its source URL, section heading, and deterministic ID.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List

from .config import ensure_dirs
from .schemas import ChunkRecord, NormalizedDocument


def make_chunk_id(doc_id: str, chunk_index: int, text: str) -> str:
    key = f"{doc_id}|{chunk_index}|{text}".encode("utf-8")
    return hashlib.sha256(key).hexdigest()[:12]


def split_text(text: str, limit: int, overlap: int) -> List[str]:
    """Split long text into overlapping windows, preferring word boundaries."""
    if len(text) <= limit:
        return [text]
    pieces: List[str] = []
    start = 0
    while start < len(text):
        end = min(start + limit, len(text))
        if end < len(text):
            word_break = text.rfind(" ", start + limit // 2, end)
            if word_break > start:
                end = word_break
        pieces.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [piece for piece in pieces if piece]


def split_table(markdown: str, limit: int) -> List[str]:
    """Split a table into groups of whole rows, repeating the header."""
    lines = markdown.splitlines()
    if len(markdown) <= limit or len(lines) <= 3:
        return [markdown]

    header, separator, rows = lines[0], lines[1], lines[2:]
    groups: List[str] = []
    current = [header, separator]
    for row in rows:
        candidate = "\n".join(current + [row])
        if len(candidate) > limit and len(current) > 2:
            groups.append("\n".join(current))
            current = [header, separator, row]
        else:
            current.append(row)
    if len(current) > 2:
        groups.append("\n".join(current))
    return groups


def load_normalized_documents(cfg: Dict[str, Any]) -> List[NormalizedDocument]:
    doc_dir = Path(cfg["paths"]["documents"])
    documents: List[NormalizedDocument] = []
    for path in sorted(doc_dir.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            documents.append(json.load(handle))
    return documents


def pack_section(heading: str, blocks: Iterable[Dict[str, str]], limit: int, overlap: int) -> List[str]:
    """Pack blocks into chunks no larger than limit, keeping rows intact."""
    prefix = f"{heading}\n" if heading else ""
    budget = max(limit - len(prefix), 64)
    units: List[str] = []
    for block in blocks:
        content = block.get("content", "").strip()
        if not content:
            continue
        if block.get("type") == "table":
            units.extend(split_table(content, budget))
        else:
            units.extend(split_text(content, budget, overlap))

    chunks: List[str] = []
    current: List[str] = []
    used = 0
    for unit in units:
        if current and used + len(unit) + 1 > budget:
            chunks.append(prefix + "\n".join(current))
            current, used = [], 0
        current.append(unit)
        used += len(unit) + 1
    if current:
        chunks.append(prefix + "\n".join(current))
    return chunks


def run_chunker(cfg: Dict[str, Any]) -> List[ChunkRecord]:
    ensure_dirs(cfg)
    chunking = cfg["chunking"]
    strategy = chunking["strategy"]
    max_chars = int(chunking["max_chars"])
    overlap = int(chunking["overlap_chars"])

    output_path = Path(cfg["paths"]["chunks"])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: List[ChunkRecord] = []

    for doc in load_normalized_documents(cfg):
        chunk_index = 0
        for section in doc["sections"]:
            texts = pack_section(section["heading"], section["blocks"], max_chars, overlap)
            for text in texts:
                record: ChunkRecord = {
                    "chunk_id": make_chunk_id(doc["doc_id"], chunk_index, text),
                    "doc_id": doc["doc_id"],
                    "chunk_index": chunk_index,
                    "text": text,
                    "section_heading": section["heading"],
                    "source_url": doc["source_url"],
                    "fetched_at": doc["fetched_at"],
                    "chunking_strategy": strategy,
                    "token_count": len(text.split()),
                    "char_count": len(text),
                }
                records.append(record)
                chunk_index += 1

    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"[chunk] complete: {len(records)} chunks -> {output_path}")
    return records


def read_chunks(cfg: Dict[str, Any]) -> List[ChunkRecord]:
    path = Path(cfg["paths"]["chunks"])
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]
