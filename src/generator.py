"""Generation stage: grounded answers from retrieved chunks only.

A single entry point, :func:`answer_query`, runs retrieval (which already
applies the safety gate), calls the configured LLM at most twice, validates the
answer, and writes ``data/answer_traces/<trace_id>.json``.

Usage from Python:
    from src.config import load_config
    from src.generator import answer_query
    result = answer_query(load_config(), "What is the expense ratio of ...?")
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from . import safety
from .config import ensure_dirs, get_llm_config
from .retriever import new_trace_id, retrieve, utc_now
from .schemas import AnswerTrace


def freshness_from_manifest(cfg: Dict[str, Any]) -> str:
    """Use the build timestamp when no selected chunk provides a fetch date."""
    path = Path(cfg["paths"]["build_manifest"])
    if path.exists():
        try:
            with path.open("r", encoding="utf-8") as handle:
                manifest = json.load(handle)
            stamp = str(manifest.get("build_timestamp", "")).replace("Z", "+00:00")
            if stamp:
                return datetime.fromisoformat(stamp).date().isoformat()
        except (ValueError, OSError, json.JSONDecodeError):
            pass
    return datetime.now(timezone.utc).date().isoformat()


def freshness_from_chunks(cfg: Dict[str, Any], selected: List[Dict[str, Any]]) -> str:
    """Freshness is the newest source fetch date among the supporting chunks."""
    dates: List[Any] = []
    for chunk in selected:
        stamp = str(chunk.get("fetched_at", "")).replace("Z", "+00:00")
        if not stamp:
            continue
        try:
            dates.append(datetime.fromisoformat(stamp).date())
        except ValueError:
            continue
    return max(dates).isoformat() if dates else freshness_from_manifest(cfg)


def safe_citation(cfg: Dict[str, Any]) -> str:
    """Return one approved URL for refusals and safe fallback answers."""
    approved = list(cfg.get("sources", {}).get("urls", []))
    configured = cfg.get("llm", {}).get("refusal_link", "")
    if configured in approved:
        return configured
    return approved[0] if approved else ""


def choose_citation(
    cfg: Dict[str, Any],
    selected: List[Dict[str, Any]],
    filter_used: Dict[str, str],
) -> str:
    """Pick exactly one approved URL, preferring the scheme that was asked about."""
    approved = set(cfg.get("sources", {}).get("urls", []))
    preferred_doc = filter_used.get("doc_id")
    for chunk in selected:
        if chunk.get("doc_id") == preferred_doc and chunk.get("source_url") in approved:
            return chunk["source_url"]
    for chunk in selected:
        if chunk.get("source_url") in approved:
            return chunk["source_url"]
    return safe_citation(cfg)


def not_found_answer(cfg: Dict[str, Any], freshness_date: str) -> str:
    """Facts-only safe answer used when evidence is missing or validation fails."""
    citation = safe_citation(cfg)
    return (
        "This fact was not found in approved sources.\n\n"
        f"Source: {citation}\n"
        f"Last updated from sources: {freshness_date}"
    )


def prompt_version(cfg: Dict[str, Any], strict: bool = False) -> str:
    version = str(cfg["llm"]["prompt_template_version"])
    return f"{version}_strict" if strict else version


def build_prompt(
    cfg: Dict[str, Any],
    query: str,
    selected: List[Dict[str, Any]],
    freshness_date: str,
    citation_url: str,
    strict: bool = False,
) -> str:
    """Build the grounded prompt; the question is PII-redacted before inclusion."""
    context_lines = []
    for chunk in selected:
        context_lines.append(
            f"[{chunk['chunk_id']} | {chunk.get('doc_id', '')} | "
            f"{chunk.get('source_url', '')} | {chunk.get('fetched_at', '')}]\n"
            f"{chunk.get('text', '')}"
        )
    extra = ""
    if strict:
        extra = (
            "STRICT MODE: your previous answer failed validation. Return no more than "
            "three short factual sentences, exactly one URL on a 'Source:' line, and the "
            "exact freshness date given below. Do not add advice or claim wording.\n"
        )
    return (
        "You answer narrow factual questions about HDFC mutual fund schemes.\n"
        "Use ONLY the context below. If the fact is not present, reply with exactly "
        '"Not found in approved sources." and the required footer.\n'
        "Rules: maximum three sentences; no advice, recommendation, prediction, "
        "comparison, performance, or return claims; never invent facts.\n"
        f"{extra}"
        "Format your entire reply as:\n"
        "<1-3 factual sentences>\n\n"
        f"Source: {citation_url}\n"
        f"Last updated from sources: {freshness_date}\n"
        "The freshness line must match that date exactly. Do not include any other URL.\n\n"
        "Context:\n"
        + "\n\n".join(context_lines)
        + "\n\nQuestion: "
        + safety.redact_pii(query)
    )


def _extract_text(response: Any) -> str:
    """Normalize SDK response shapes to a plain answer string."""
    if isinstance(response, str):
        return response.strip()
    choices = getattr(response, "choices", None)
    if choices:
        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            return "".join(getattr(part, "text", "") for part in content).strip()
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text.strip()
    content = getattr(response, "content", None)
    if isinstance(content, list) and content:
        return str(getattr(content[0], "text", content[0])).strip()
    raise RuntimeError("LLM returned an answer in an unsupported format")


def _call_llm(cfg: Dict[str, Any], prompt: str, llm_cfg: Dict[str, Any] | None = None) -> str:
    """Call the configured provider lazily; fail clearly if it is not available."""
    settings = llm_cfg or get_llm_config(cfg)
    provider = settings["provider"]
    model = settings["model"]
    api_key = settings["api_key"]

    if provider == "groq":
        try:
            from groq import Groq
        except ImportError as exc:
            raise RuntimeError(
                "Groq SDK is missing. Install it with 'pip install -r requirements.txt'."
            ) from exc
        client = Groq(api_key=api_key)
        return _extract_text(
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300,
            )
        )
    if provider == "openai":
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("OpenAI SDK is missing; install it to use provider 'openai'.") from exc
        client = OpenAI(api_key=api_key)
        return _extract_text(
            client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=300,
            )
        )
    if provider == "anthropic":
        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise RuntimeError("Anthropic SDK is missing; install it to use provider 'anthropic'.") from exc
        client = Anthropic(api_key=api_key)
        return _extract_text(
            client.messages.create(
                model=model,
                max_tokens=300,
                messages=[{"role": "user", "content": prompt}],
            )
        )
    if provider == "gemini":
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise RuntimeError("Gemini SDK is missing; install it to use provider 'gemini'.") from exc
        genai.configure(api_key=api_key)
        return _extract_text(genai.GenerativeModel(model).generate_content(prompt))
    if provider == "mistral":
        try:
            from mistralai import Mistral
        except ImportError as exc:
            raise RuntimeError("Mistral SDK is missing; install it to use provider 'mistral'.") from exc
        client = Mistral(api_key=api_key)
        return _extract_text(
            client.chat.complete(
                model=model,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=300,
            )
        )
    raise ValueError(f"Unsupported LLM provider in config.yaml: {provider}")


def write_answer_trace(cfg: Dict[str, Any], trace: AnswerTrace) -> Path | None:
    ensure_dirs(cfg)
    path = Path(cfg["paths"]["answer_traces"]) / f"{trace['trace_id']}.json"
    try:
        with path.open("w", encoding="utf-8") as handle:
            json.dump(trace, handle, ensure_ascii=False, indent=2)
        return path
    except OSError:
        return None


def read_latest_answer_trace(cfg: Dict[str, Any]) -> AnswerTrace | None:
    """Return the newest answer trace for the UI inspector."""
    directory = Path(cfg["paths"]["answer_traces"])
    files = sorted(directory.glob("*.json"), key=lambda path: path.stat().st_mtime)
    if not files:
        return None
    with files[-1].open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _finalize(
    cfg: Dict[str, Any],
    retrieval_trace: Dict[str, Any],
    *,
    status: str,
    answer: str,
    citation_url: str,
    freshness_date: str,
    validation_passed: bool,
    validation_errors: Optional[List[str]] = None,
    raw_answer: str = "",
    model: str = "",
    provider: str = "",
    version: str = "",
    used_fallback: bool = False,
) -> Dict[str, Any]:
    trace: AnswerTrace = {
        "trace_id": retrieval_trace["trace_id"],
        "timestamp": utc_now(),
        "query": retrieval_trace["query"],
        "selected_chunk_ids": [item["chunk_id"] for item in retrieval_trace["selected"]],
        "provider": provider or cfg["llm"]["provider"],
        "model": model,
        "prompt_template_version": version,
        "raw_answer": raw_answer or answer,
        "validated_answer": answer,
        "citation_url": citation_url,
        "freshness_date": freshness_date,
        "validation_passed": validation_passed,
        "status": status,
        "validation_errors": validation_errors or [],
        "used_fallback": used_fallback,
    }
    write_answer_trace(cfg, trace)
    mode = version or ("safety-gate" if status == "rejected" else "not-found")
    if used_fallback:
        mode = f"{mode}+fallback"
    return {
        "trace_id": trace["trace_id"],
        "query_id": trace["trace_id"],
        "status": status,
        "outcome": status,
        "classification": retrieval_trace.get("intent") or retrieval_trace.get("status") or "ok",
        "refusal_reason": retrieval_trace.get("rejection") if status != "ok" else None,
        "answer": answer,
        "citation_url": citation_url,
        "freshness_date": freshness_date,
        "validation_passed": validation_passed,
        "validation_errors": validation_errors or [],
        "validation": {"passed": validation_passed, "errors": validation_errors or []},
        "generation_mode": mode,
        "selected_chunk_ids": trace["selected_chunk_ids"],
        "used_fallback": used_fallback,
    }


def answer_query(cfg: Dict[str, Any], query: str, trace_id: str | None = None) -> Dict[str, Any]:
    """Safety gate -> retrieval -> grounded generation -> validation -> trace."""
    ensure_dirs(cfg)
    retrieval_trace = retrieve(cfg, query, trace_id=trace_id or new_trace_id())

    # Guardrail or infra rejections never reach the LLM.
    if retrieval_trace.get("status") in {"pii", "intent", "error"}:
        rejection = retrieval_trace["rejection"]
        citation = safe_citation(cfg) if retrieval_trace.get("status") == "intent" else ""
        return _finalize(
            cfg, retrieval_trace,
            status="rejected",
            answer=rejection,
            citation_url=citation,
            freshness_date="",
            validation_passed=True,
        )

    if not retrieval_trace["found"]:
        freshness = freshness_from_chunks(cfg, [])
        return _finalize(
            cfg, retrieval_trace,
            status="not_found",
            answer=not_found_answer(cfg, freshness),
            citation_url=safe_citation(cfg),
            freshness_date=freshness,
            validation_passed=True,
            used_fallback=True,
        )

    selected = retrieval_trace["selected"]
    freshness = freshness_from_chunks(cfg, selected)
    citation = choose_citation(cfg, selected, retrieval_trace["filter_used"])
    llm_cfg = get_llm_config(cfg)  # fails early with a clear message if key/model missing

    raw_answer = _call_llm(
        cfg,
        build_prompt(cfg, query, selected, freshness, citation, strict=False),
        llm_cfg,
    )
    version = prompt_version(cfg)
    valid, errors = safety.validate_answer(raw_answer, cfg, expected_freshness_date=freshness)
    answer = raw_answer.strip()

    if not valid:
        # One stricter retry before the safe fallback.
        version = prompt_version(cfg, strict=True)
        raw_answer = _call_llm(
            cfg,
            build_prompt(cfg, query, selected, freshness, citation, strict=True),
            llm_cfg,
        )
        valid, errors = safety.validate_answer(raw_answer, cfg, expected_freshness_date=freshness)
        answer = raw_answer.strip()

    used_fallback = not valid
    if used_fallback:
        answer = not_found_answer(cfg, freshness)

    parsed = safety.parse_answer(answer)
    return _finalize(
        cfg, retrieval_trace,
        status="ok",
        answer=answer,
        citation_url=parsed["citation_url"] or citation,
        freshness_date=parsed["freshness_date"] or freshness,
        validation_passed=valid,
        validation_errors=errors,
        raw_answer=raw_answer,
        model=llm_cfg.get("model", ""),
        provider=llm_cfg.get("provider", cfg["llm"]["provider"]),
        version=version,
        used_fallback=used_fallback,
    )


# Friendly alias for callers (UI / tests).
generate = answer_query
