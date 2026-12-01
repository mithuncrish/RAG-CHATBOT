"""Load configuration and secrets for the RAG pipeline.

All pipeline settings come from config.yaml; all secrets and the LLM model ID
come from .env. No URL, path, model, or key is hard-coded elsewhere.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

import yaml
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_REQUIRED_SECTIONS = (
    "sources",
    "paths",
    "fetching",
    "chunking",
    "embedding",
    "vector_db",
    "retrieval",
    "llm",
)
_PATH_KEYS = (
    "raw_pages",
    "documents",
    "chunks",
    "embeddings",
    "chroma_db",
    "build_manifest",
    "retrieval_traces",
    "answer_traces",
)


def validate_config(cfg: Dict[str, Any]) -> None:
    """Fail fast on missing or empty required settings."""
    for section in _REQUIRED_SECTIONS:
        if section not in cfg or not isinstance(cfg[section], dict):
            raise ValueError(f"config.yaml is missing required section: {section}")

    urls = cfg["sources"].get("urls")
    if not isinstance(urls, list) or not urls:
        raise ValueError("config.yaml sources.urls must be a non-empty list")

    paths = cfg["paths"]
    for key in _PATH_KEYS:
        if not paths.get(key):
            raise ValueError(f"config.yaml paths.{key} is missing")

    for section, keys in {
        "chunking": ("strategy", "max_chars", "overlap_chars"),
        "embedding": ("model",),
        "vector_db": ("type", "collection_name"),
        "retrieval": ("top_k", "min_similarity"),
        "llm": ("provider", "prompt_template_version", "refusal_link"),
    }.items():
        for key in keys:
            if cfg[section].get(key) is None:
                raise ValueError(f"config.yaml {section}.{key} is missing")


def load_config(path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Read config.yaml and resolve all relative paths against the project root."""
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as handle:
        loaded = yaml.safe_load(handle)
    if not isinstance(loaded, dict):
        raise ValueError(f"Config file must contain a YAML mapping: {config_path}")

    resolved = dict(loaded)
    resolved["paths"] = {
        name: str((PROJECT_ROOT / value).resolve())
        if not Path(value).is_absolute()
        else str(Path(value))
        for name, value in loaded.get("paths", {}).items()
    }
    # Vercel/serverless: prefer lightweight local index and writable trace dir.
    if os.getenv("VERCEL") or os.getenv("RAG_RUNTIME") == "vercel":
        resolved.setdefault("retrieval", {})["backend"] = "local"
        resolved.setdefault("embedding", {})["query_provider"] = os.getenv("QUERY_EMBED_PROVIDER", "groq")
        trace_dir = os.getenv("RAG_TRACE_DIR", "/tmp/rag-traces")
        resolved["paths"]["retrieval_traces"] = str((Path(trace_dir) / "retrieval_traces").resolve())
        resolved["paths"]["answer_traces"] = str((Path(trace_dir) / "answer_traces").resolve())
    validate_config(resolved)
    return resolved


def load_env(env_path: str | Path = ".env") -> Dict[str, str]:
    """Load .env into the process environment and return known keys."""
    path = Path(env_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    load_dotenv(dotenv_path=path, override=False)

    keys = (
        "GROQ_API_KEY",
        "GROQ_MODEL",
        "GEMINI_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "MISTRAL_API_KEY",
    )
    return {key: os.getenv(key, "") for key in keys}


def get_env(name: str, default: str = "", required: bool = False) -> str:
    """Return an environment value, optionally failing with a clear message."""
    value = os.getenv(name, default)
    if required and not value:
        raise RuntimeError(
            f"Missing {name}. Copy .env.example to .env and set a real value."
        )
    return value


def get_embedding_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return the single embedding config snapshot used by ingestion AND retrieval."""
    embedding = cfg["embedding"]
    return {
        "model": embedding["model"],
        "revision": embedding.get("revision"),
        "normalize": bool(embedding.get("normalize", True)),
        "dimension": embedding.get("dimension"),  # resolved at build time
    }


def get_llm_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Return provider settings with the key/model read from .env."""
    provider = cfg["llm"]["provider"]
    key_env = {
        "groq": ("GROQ_API_KEY", "GROQ_MODEL"),
        "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL"),
        "openai": ("OPENAI_API_KEY", "OPENAI_MODEL"),
        "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL"),
        "mistral": ("MISTRAL_API_KEY", "MISTRAL_MODEL"),
    }.get(provider)
    if key_env is None:
        raise ValueError(f"Unsupported LLM provider in config.yaml: {provider}")

    key_name, model_name = key_env
    return {
        "provider": provider,
        "api_key": get_env(key_name, required=True),
        "model": get_env(model_name) or get_env("GROQ_MODEL", "qwen/qwen3.8-27b"),
        "prompt_template_version": cfg["llm"]["prompt_template_version"],
        "refusal_link": cfg["llm"]["refusal_link"],
    }


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Create artifact directories when possible (read-only FS on Vercel)."""
    paths = cfg["paths"]
    for name in ("raw_pages", "documents", "chroma_db", "retrieval_traces", "answer_traces"):
        try:
            Path(paths[name]).mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
    for name in ("chunks", "embeddings"):
        try:
            Path(paths[name]).parent.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass
