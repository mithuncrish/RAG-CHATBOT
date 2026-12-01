"""FastAPI entrypoint for Vercel Python runtime.

Vercel detects ``app`` in ``api/index.py`` and serves it as a serverless ASGI
function. The UI is served from ``public/`` as static assets.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from src.config import ensure_dirs, load_config, load_env
from src.generator import answer_query
from src.local_index import load_index
from src.safety import redact_pii

load_env()
cfg = load_config()  # config.py applies Vercel-safe defaults when VERCEL is set
ensure_dirs(cfg)

app = FastAPI(title="Groww MF Facts-only RAG API", docs_url="/api/docs", openapi_url="/api/openapi.json")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in os.getenv("CORS_ORIGINS", "*").split(",") if o.strip()],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {"ok": True, "backend": "fastapi-vercel", "retrieval_backend": cfg["retrieval"]["backend"]}


@app.get("/api/sources")
def sources() -> Dict[str, Any]:
    return {"urls": cfg["sources"]["urls"], "count": len(cfg["sources"]["urls"])}


@app.get("/api/meta")
def meta() -> Dict[str, Any]:
    try:
        _, chunks = load_index(cfg)
        index_ok = True
        count = len(chunks)
    except Exception as exc:
        index_ok = False
        count = 0
        err = str(exc)
    else:
        err = None
    return {
        "ok": index_ok,
        "index_chunks": count,
        "model": os.getenv("GROQ_MODEL", ""),
        "disclaimer": "Facts-only. No investment advice.",
        "error": err,
    }


@app.post("/api/ask")
def ask(req: AskRequest) -> Dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")
    try:
        result = answer_query(cfg, question)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Unable to answer: {exc}") from exc
    result["display_question"] = redact_pii(question)
    return result
