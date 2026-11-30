"""Guardrails for the query pipeline.

Pre-query: detect PII (never log or prompt with the raw value) and classify
disallowed intents (advice, prediction, comparison, portfolio).
Post-generation: validate answer shape, citation, freshness line, and wording.

No network access and no LLM calls happen in this module.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Tuple

PII_MESSAGE = (
    "I can't process questions that may contain personal information. "
    "Please remove those details and ask a general factual question."
)

_PII_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("PAN", re.compile(r"\b[A-Z]{5}[0-9]{4}[A-Z]\b")),
    ("AADHAAR", re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")),
    ("EMAIL", re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)),
    ("PHONE", re.compile(r"(?<!\d)(?:\+91[\s-]?)?[6-9]\d{9}(?!\d)")),
    (
        "ACCOUNT",
        re.compile(
            r"\b(?:a\s*/?\s*c|account(?:\s*(?:no\.?|number|#))?)"
            r"\s*[:\-]?\s*\d{6,18}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "OTP",
        re.compile(
            r"\b(?:otp|one[\s-]time\s+password)\s*[:\-]?\s*\d{4,8}\b",
            re.IGNORECASE,
        ),
    ),
)

_INTENT_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    (
        "advice",
        re.compile(
            r"\b(?:should\s+i|should\s+we|should\s+one|what\s+should\s+i|"
            r"recommend(?:ation|ations|ed)?|suggest|advice|"
            r"is\s+it\s+(?:good|better|safe)\s+to\s+(?:buy|invest)|"
            r"can\s+i\s+buy|buy\s+this|sell\s+this)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "prediction",
        re.compile(
            r"\b(?:will\s+(?:it|this\s+fund|the\s+fund)\s+"
            r"(?:give|fetch|generate|provide|earn)?\s*"
            r"(?:good|high|better|expected)?\s*returns?|"
            r"predict|forecast|future\s+returns?|expected\s+returns?|"
            r"how\s+much\s+return\s+will)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "comparison",
        re.compile(
            r"\b(?:which\s+(?:is|of)\s+(?:the\s+)?best|"
            r"(?:what|which)\s+is\s+(?:the\s+)?best|best\s+(?:fund|scheme|option)|"
            r"compare|comparison|better\s+than|versus|vs\.?|"
            r"top\s+(?:fund|funds|scheme|schemes)|highest\s+returns?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "portfolio",
        re.compile(
            r"\b(?:build\s+(?:a|me\s+a)?\s*portfolio|portfolio\s+for\s+me|"
            r"my\s+portfolio|allocate\s+(?:my|funds|money)|diversify\s+my)\b",
            re.IGNORECASE,
        ),
    ),
)

_REFUSALS = {
    "advice": (
        "I can only provide factual information from the approved sources and "
        "cannot recommend whether to buy or sell."
    ),
    "prediction": (
        "I can only provide factual information from the approved sources and "
        "cannot predict returns or future performance."
    ),
    "comparison": (
        "I can only provide factual information from the approved sources and "
        "cannot compare or rank funds by performance."
    ),
    "portfolio": (
        "I can only provide factual information from the approved sources and "
        "cannot build or allocate a portfolio."
    ),
}

_BANNED_CLAIMS: Tuple[re.Pattern[str], ...] = tuple(
    re.compile(pattern, re.IGNORECASE)
    for pattern in (
        r"\byou should\b",
        r"\bshould\s+(?:i|you|we|one)\b",
        r"\brecommend(?:ed|ation|ations)?\b",
        r"\bguaranteed\b",
        r"\brisk[-\s]free\b",
        r"\bbest\s+(?:fund|scheme|option|choice)\b",
        r"\btop\s+(?:fund|funds|scheme|schemes)\b",
        r"\b(?:good|high|better|expected|future|guaranteed)\s+returns?\b",
        r"\bwill\s+(?:give|fetch|generate|provide)\b.{0,30}\breturns?\b",
        r"\boutperform\b",
        r"\bbuy\s+(?:this|the)\b",
        r"\bsell\s+(?:this|the)\b",
        r"\binvest\s+now\b",
        r"\bportfolio\b",
        r"\bpredict(?:ion)?\b",
        r"\bforecast\b",
        r"\bprofit\b",
        r"\badvice\b",
    )
)

_FRESHNESS_LINE = re.compile(
    r"^Last updated from sources:\s*(\d{4}-\d{2}-\d{2})\s*$", re.MULTILINE
)
_SOURCE_LINE = re.compile(r"^Source:\s*(https?://\S+)\s*$", re.MULTILINE)
_URL_PATTERN = re.compile(r"https?://[^\s<>)\]]+")
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def _pii_spans(text: str) -> List[Tuple[int, int, str]]:
    """Return non-overlapping (start, end, type) spans, longest match first."""
    spans: List[Tuple[int, int, str]] = []
    for kind, pattern in _PII_PATTERNS:
        for match in pattern.finditer(text):
            spans.append((match.start(), match.end(), kind))
    spans.sort(key=lambda span: (span[0], -(span[1] - span[0])))
    kept: List[Tuple[int, int, str]] = []
    for start, end, kind in spans:
        if any(start < other_end and other_start < end for other_start, other_end, _ in kept):
            continue
        kept.append((start, end, kind))
    return kept


def detect_pii(text: str) -> List[str]:
    """Return the types of PII found in ``text`` (never the values themselves)."""
    return list(dict.fromkeys(kind for _, _, kind in _pii_spans(text or "")))


def redact_pii(text: str) -> str:
    """Replace PII values with ``[REDACTED:<TYPE>]`` for safe trace logging."""
    source = text or ""
    spans = _pii_spans(source)
    if not spans:
        return source
    pieces: List[str] = []
    cursor = 0
    for start, end, kind in spans:
        pieces.append(source[cursor:start])
        pieces.append(f"[REDACTED:{kind}]")
        cursor = end
    pieces.append(source[cursor:])
    return "".join(pieces)


def classify_intent(query: str) -> str | None:
    """Return advice / prediction / comparison / portfolio, or None."""
    for intent, pattern in _INTENT_PATTERNS:
        if pattern.search(query or ""):
            return intent
    return None


def refusal_message(cfg: Dict[str, Any], intent: str | None = None) -> str:
    """Fixed polite facts-only refusal plus exactly one approved link."""
    approved = set(cfg.get("sources", {}).get("urls", []))
    link = cfg.get("llm", {}).get("refusal_link", "")
    if link not in approved:
        link = next(iter(approved), "")
    prefix = _REFUSALS.get(intent or "", "I can only provide factual information from the approved sources.")
    return f"{prefix} You can review scheme facts here: {link}".strip()


def check_query(query: str, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Single pre-query gate used before any embedding, DB search, or LLM call."""
    redacted = redact_pii(query)
    pii_types = detect_pii(query)
    if pii_types:
        return {
            "status": "pii",
            "pii_types": pii_types,
            "intent": None,
            "redacted_query": redacted,
            "message": PII_MESSAGE,
        }
    intent = classify_intent(query)
    if intent:
        return {
            "status": "intent",
            "pii_types": [],
            "intent": intent,
            "redacted_query": redacted,
            "message": refusal_message(cfg, intent),
        }
    return {
        "status": "ok",
        "pii_types": [],
        "intent": None,
        "redacted_query": redacted,
        "message": "",
    }


def parse_answer(answer: str) -> Dict[str, Any]:
    """Split an answer into factual sentences, citation, and freshness date."""
    text = answer or ""
    source_match = _SOURCE_LINE.search(text)
    freshness_match = _FRESHNESS_LINE.search(text)
    body_lines = [
        line for line in text.splitlines()
        if not line.strip().startswith("Source:")
        and not line.strip().startswith("Last updated from sources:")
    ]
    body = " ".join(line.strip() for line in body_lines if line.strip())
    sentences = [part.strip() for part in _SENTENCE_SPLIT.split(body) if part.strip()]
    return {
        "factual_text": body,
        "sentences": sentences,
        "citation_url": source_match.group(1).rstrip(".,;") if source_match else "",
        "freshness_date": freshness_match.group(1) if freshness_match else "",
    }


def validate_answer(
    answer: str,
    cfg: Dict[str, Any],
    expected_freshness_date: str | None = None,
) -> Tuple[bool, List[str]]:
    """Check sentence count, one approved URL, freshness format, and wording."""
    errors: List[str] = []
    parsed = parse_answer(answer)
    approved = set(cfg.get("sources", {}).get("urls", []))

    if not 1 <= len(parsed["sentences"]) <= 3:
        errors.append(f"answer must have 1-3 factual sentences (found {len(parsed['sentences'])})")

    urls = [url.rstrip(".,;") for url in _URL_PATTERN.findall(answer or "")]
    if len(urls) != 1:
        errors.append(f"answer must contain exactly one URL (found {len(urls)})")
    elif urls[0] not in approved:
        errors.append(f"citation is not an approved source URL: {urls[0]}")
    if parsed["citation_url"] != (urls[0] if urls else ""):
        errors.append("citation must be on its own 'Source: <url>' line")

    if not parsed["freshness_date"]:
        errors.append("missing 'Last updated from sources: YYYY-MM-DD' line")
    else:
        try:
            datetime.strptime(parsed["freshness_date"], "%Y-%m-%d")
        except ValueError:
            errors.append(f"invalid freshness date: {parsed['freshness_date']}")
        if expected_freshness_date and parsed["freshness_date"] != expected_freshness_date:
            errors.append(
                f"freshness date {parsed['freshness_date']} does not match source date "
                f"{expected_freshness_date}"
            )

    lowered = parsed["factual_text"]
    for pattern in _BANNED_CLAIMS:
        if pattern.search(lowered):
            errors.append(f"banned claim wording: {pattern.pattern}")
            break

    return (not errors), errors
