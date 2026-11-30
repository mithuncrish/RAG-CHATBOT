"""Typed artifact records shared by every pipeline stage and the UI inspector."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, TypedDict, Union


class RawPageArtifact(TypedDict):
    doc_id: str
    source_url: str
    fetched_at: str
    http_status: Union[int, None]
    content_hash: str
    page_title: str
    raw_html: str
    fetch_error: Union[str, None]


class TextBlock(TypedDict):
    type: Literal["text"]
    content: str


class TableBlock(TypedDict):
    type: Literal["table"]
    content: str


Block = Union[TextBlock, TableBlock]


class DocumentSection(TypedDict):
    heading: str
    level: int
    blocks: List[Block]


class NormalizedDocument(TypedDict):
    doc_id: str
    source_url: str
    fetched_at: str
    title: str
    sections: List[DocumentSection]


class ChunkRecord(TypedDict):
    chunk_id: str
    doc_id: str
    chunk_index: int
    text: str
    section_heading: str
    source_url: str
    fetched_at: str
    chunking_strategy: str
    token_count: int
    char_count: int


class EmbeddingRecord(TypedDict):
    chunk_id: str
    embedding_model: str
    model_revision: Union[str, None]
    dimension: int
    vector: List[float]


class _RetrievalTraceOptional(TypedDict, total=False):
    status: str  # ok / pii / intent / index_error
    rejection: Union[str, None]
    intent: Union[str, None]


class RetrievalTrace(_RetrievalTraceOptional):
    trace_id: str
    timestamp: str
    query: str  # redacted
    filter_used: Dict[str, str]
    candidates: List[Dict[str, Any]]
    selected: List[Dict[str, Any]]
    found: bool


class _AnswerTraceOptional(TypedDict, total=False):
    status: str  # ok / rejected / not_found
    validation_errors: List[str]
    used_fallback: bool


class AnswerTrace(_AnswerTraceOptional):
    trace_id: str
    timestamp: str
    query: str  # redacted
    selected_chunk_ids: List[str]
    provider: str
    model: str
    prompt_template_version: str
    raw_answer: str
    validated_answer: str
    citation_url: str
    freshness_date: str
    validation_passed: bool


class BuildManifest(TypedDict):
    build_timestamp: str
    source_urls: List[str]
    sources: List[Dict[str, str]]
    chunking_config: Dict[str, Any]
    embedding_model: str
    model_revision: Union[str, None]
    dimension: int
    collection_name: str
    document_count: int
    chunk_count: int
    embedding_count: int
