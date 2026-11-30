"""Guardrail tests for step 7: PII, intent, refusal, and answer validation."""

from src import safety


def make_cfg():
    return {
        "sources": {"urls": ["https://example.com/amc", "https://example.com/fund"]},
        "llm": {
            "refusal_link": "https://example.com/amc",
            "prompt_template_version": "v1",
        },
    }


GOOD_ANSWER = (
    "Expense ratio: 0.98. Exit load: Nil.\n\n"
    "Source: https://example.com/fund\n"
    "Last updated from sources: 2026-11-28"
)


def test_pii_types_are_detected_and_values_redacted():
    query = (
        "Email test@example.com, PAN ABCDE1234F, Aadhaar 1234 5678 9012, "
        "phone 9876543210, account number 123456789012, OTP 123456"
    )
    types = safety.detect_pii(query)
    for expected in ("EMAIL", "PAN", "AADHAAR", "PHONE", "ACCOUNT", "OTP"):
        assert expected in types

    redacted = safety.redact_pii(query)
    for value in ("test@example.com", "ABCDE1234F", "1234 5678 9012", "9876543210", "123456"):
        assert value not in redacted
    assert "[REDACTED:EMAIL]" in redacted
    assert "[REDACTED:PAN]" in redacted
    assert safety.detect_pii(redacted) == []


def test_pii_query_is_rejected_without_a_raw_value_in_the_message():
    decision = safety.check_query("my email is test@example.com", make_cfg())
    assert decision["status"] == "pii"
    assert "test@example.com" not in decision["message"]
    assert "personal information" in decision["message"]


def test_intents_are_classified_and_refused_before_generation():
    cases = {
        "Should I buy this fund?": "advice",
        "Will it give good returns?": "prediction",
        "Which is best, fund A or fund B?": "comparison",
        "Build a portfolio for me.": "portfolio",
    }
    for query, expected in cases.items():
        assert safety.classify_intent(query) == expected
        decision = safety.check_query(query, make_cfg())
        assert decision["status"] == "intent"
        assert decision["intent"] == expected
        assert decision["message"].count("https://") == 1
        assert "https://example.com/amc" in decision["message"]

    assert safety.classify_intent("What is the expense ratio of this fund?") is None
    assert safety.check_query("What is the exit load?", make_cfg())["status"] == "ok"


def test_valid_answer_passes_validation():
    valid, errors = safety.validate_answer(GOOD_ANSWER, make_cfg(), "2026-11-28")
    assert valid, errors
    parsed = safety.parse_answer(GOOD_ANSWER)
    assert len(parsed["sentences"]) == 2
    assert parsed["citation_url"] == "https://example.com/fund"
    assert parsed["freshness_date"] == "2026-11-28"


def test_invalid_answers_are_rejected():
    cases = {
        "too many sentences": GOOD_ANSWER.replace(
            "Expense ratio: 0.98. Exit load: Nil.",
            "One. Two. Three. Four.",
        ),
        "two urls": GOOD_ANSWER.replace(
            "Source: https://example.com/fund",
            "Source: https://example.com/fund See https://example.com/amc",
        ),
        "no url": GOOD_ANSWER.replace("Source: https://example.com/fund", ""),
        "unapproved url": GOOD_ANSWER.replace("example.com/fund", "unapproved.com/fund"),
        "bad freshness": GOOD_ANSWER.replace("2026-11-28", "yesterday"),
        "wrong freshness": GOOD_ANSWER.replace("2026-11-28", "2026-11-27"),
        "banned claim": GOOD_ANSWER.replace("Exit load: Nil.", "This is the best fund."),
    }
    for name, answer in cases.items():
        valid, errors = safety.validate_answer(answer, make_cfg(), "2026-11-28")
        assert not valid, f"{name} should fail validation"
        assert errors
