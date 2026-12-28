from types import SimpleNamespace

import pytest

from forge_core.observability.options import ObservationOptions, redact
from forge_core.observability.usage import (
    PriceBook, calculate_cost, normalize_usage, token_usage, usage_dict,
)
from forge_core.runtime.state import ModelUsageUpdate, TokenUsage


def test_no_report_is_distinct_from_reported_zero():
    assert normalize_usage("anthropic", None) is None
    assert calculate_cost(None, {}) is None
    zero = normalize_usage("anthropic", {"input_tokens": 0, "output_tokens": 0})
    assert calculate_cost(zero, {}) == "0"
    with pytest.raises(ValueError):
        normalize_usage("anthropic", {"input_tokens": False, "output_tokens": 0})


def test_disjoint_cache_components_and_exact_price():
    raw = {"prompt_tokens": 10, "completion_tokens": 2,
           "prompt_tokens_details": {"cached_tokens": 3, "cache_write_tokens": 2}}
    usage = normalize_usage("openai_chat", raw)
    assert token_usage("openai_chat", raw) == TokenUsage(5, 2, 2, 3)
    rates = {"input_tokens": "0.1", "output_tokens": "1.5",
             "cache_write_tokens": "2", "cache_read_tokens": "0.01"}
    book = PriceBook({"revision": "fixture", "source": "offline", "currency": "USD",
                      "rates": [{"provider": "openai_chat", "model": "m", "per_million": rates}]})
    rates["input_tokens"] = "99"
    assert calculate_cost(usage, book.lookup("openai_chat", "m")) == "0.00000753"
    assert calculate_cost(usage, book.lookup("openai_chat", "missing")) is None
    assert calculate_cost(usage, {"input_tokens": "1"}) is None
    assert ObservationOptions(prices=book).prices is book


def test_stream_updates_preserve_unreported_fields_and_final_snapshot():
    start = usage_dict(SimpleNamespace(input_tokens=4, output_tokens=None))
    end = usage_dict(SimpleNamespace(input_tokens=None, output_tokens=3))
    assert start == {"input_tokens": 4} and end == {"output_tokens": 3}
    raw = {**start, **end}
    final = ModelUsageUpdate(token_usage("anthropic", raw), raw_usage=raw, usage_is_final=True)
    assert final.usage.total_tokens == 7
    assert final.request_usage is None
    assert token_usage("anthropic", raw) == final.usage


def test_redaction_does_not_mutate_the_original():
    original = {"Authorization": "Bearer private-key", "nested": ["Bearer test-value", "secret-value"]}
    assert redact(original, ["secret-value"]) == {
        "Authorization": "[REDACTED]", "nested": ["Bearer [REDACTED]", "[REDACTED]"]}
    assert original["nested"][0] == "Bearer test-value"
    with pytest.raises(ValueError):
        ObservationOptions(endpoint="https://example.invalid/v1/traces")
