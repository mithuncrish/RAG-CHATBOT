"""FastAPI entrypoint for Vercel Python runtime.

Vercel detects ``app`` in ``api/index.py`` and serves it as a serverless ASGI
function. The UI is served from ``public/`` as static assets.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

# Ensure project root is importable on Vercel (`from src...` imports).
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

_init_error: str | None = None
cfg: Dict[str, Any] = {
    "sources": {"urls": []},
    "paths": {
        "retrieval_traces": "/tmp/rag-traces/retrieval_traces",
        "answer_traces": "/tmp/rag-traces/answer_traces",
    },
    "retrieval": {"backend": "local"},
    "llm": {"refusal_link": ""},
}

try:
    from src.config import ensure_dirs, load_config, load_env
    from src.generator import answer_query
    from src.local_index import load_index
    from src.safety import redact_pii

    load_env()
    cfg = load_config()  # config.py applies Vercel-safe defaults when VERCEL is set
    ensure_dirs(cfg)
except Exception as exc:
    _init_error = f"{type(exc).__name__}: {exc}"

    def answer_query(cfg: Dict[str, Any], question: str) -> Dict[str, Any]:  # type: ignore[override]
        raise RuntimeError(_init_error)

    def load_index(cfg: Dict[str, Any]):
        raise RuntimeError(_init_error)

    def redact_pii(text: str) -> str:
        return text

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
        "ok": index_ok and not _init_error,
        "index_chunks": count,
        "model": os.getenv("GROQ_MODEL", ""),
        "disclaimer": "Facts-only. No investment advice.",
        "error": err or _init_error,
    }


@app.exception_handler(HTTPException)
async def http_exception_handler(request: Request, exc: HTTPException):
    # Frontend expects JSON with a detail field.
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    return JSONResponse(status_code=500, content={"detail": f"Internal server error: {exc}"})


def _error_result(question: str, detail: str) -> Dict[str, Any]:
    safe_q = redact_pii(question)
    citation = (cfg.get("llm", {}) or {}).get("refusal_link") or (cfg.get("sources", {}).get("urls") or [""])[0]
    return {
        "trace_id": "",
        "query_id": "",
        "status": "error",
        "outcome": "error",
        "classification": "error",
        "refusal_reason": detail,
        "answer": "I could not answer this question right now. Please check the service configuration and try again.",
        "citation_url": citation,
        "freshness_date": "",
        "validation_passed": False,
        "validation_errors": [detail],
        "validation": {"passed": False, "errors": [detail]},
        "generation_mode": "error",
        "selected_chunk_ids": [],
        "used_fallback": True,
        "display_question": safe_q,
    }


@app.post("/api/ask")
def ask(req: AskRequest) -> Dict[str, Any]:
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question is required")
    if _init_error:
        return _error_result(question, f"Service init error: {_init_error}")
    try:
        result = answer_query(cfg, question)
    except Exception as exc:
        return _error_result(question, f"Unable to answer: {exc}")
    result["display_question"] = redact_pii(question)
    return result
