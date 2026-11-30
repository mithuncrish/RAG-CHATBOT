"""Command-line entry point for the RAG ingestion pipeline.

Stages are added incrementally: load (now), normalize, chunk, embed, index.
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, Tuple

from .config import load_config
from .loader import run_loader
from .normalizer import run_normalizer
from .chunker import run_chunker
from .embedder import run_embedder
from .vector_store import run_vector_store


def run_ingestion(cfg: Dict[str, Any], stages: Tuple[str, ...] = ("load",)) -> None:
    if "load" in stages:
        run_loader(cfg)
    if "normalize" in stages:
        run_normalizer(cfg)
    if "chunk" in stages:
        run_chunker(cfg)
    if "embed" in stages:
        run_embedder(cfg)
    if "index" in stages:
        run_vector_store(cfg)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RAG pipeline stages")
    parser.add_argument("--stage", default="load", choices=["load", "normalize", "chunk", "embed", "index", "all"])
    args = parser.parse_args()

    cfg = load_config()
    if args.stage == "all":
        stages = ("load", "normalize", "chunk", "embed", "index")
    else:
        stages = (args.stage,)
    run_ingestion(cfg, stages)


if __name__ == "__main__":
    main()
