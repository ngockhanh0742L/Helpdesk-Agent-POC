"""Check school API configuration offline with a mock SDK client."""

from types import SimpleNamespace
from unittest.mock import call, patch

import httpx
import openai
import pytest

from sentineldesk.llm import SCHOOL_API_URL, ModelError, RequestBudget, chat, get_client


@pytest.fixture
def sdk(monkeypatch):
    """Isolate the cached client and replace any local credentials with test values."""
    monkeypatch.setenv("OPENAI_BASE_URL", SCHOOL_API_URL)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    get_client.cache_clear()
    with patch("openai.OpenAI") as constructor:
        yield constructor
    get_client.cache_clear()


def test_school_client(sdk, monkeypatch):
    """Accept a trailing slash and reuse the client for subsequent model turns."""
    monkeypatch.setenv("OPENAI_BASE_URL", SCHOOL_API_URL + "/")
    assert get_client() is get_client()
    sdk.assert_called_once_with(
        api_key="test-key", base_url="https://api-fit.hcmus.edu.vn/v1", timeout=30, max_retries=0
    )


@pytest.mark.parametrize("url", ["", "https://example.org/v1", SCHOOL_API_URL + "/other"])
def test_rejects_unexpected_endpoint(sdk, monkeypatch, url):
    """Reject missing or unrelated endpoints before handing the key to the SDK."""
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    with pytest.raises(RuntimeError, match="OPENAI_BASE_URL"):
        get_client()
    sdk.assert_not_called()


@pytest.mark.parametrize("key", ["", "  ", "your_school_api_key"])
def test_rejects_unconfigured_key(sdk, monkeypatch, key):
    """Stop locally if the key is blank or still contains the template value."""
    monkeypatch.setenv("OPENAI_API_KEY", key)
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        get_client()
    sdk.assert_not_called()


@pytest.mark.parametrize("reason", ["api_timeout", "connection_failed", "api_error"])
def test_provider_errors_are_sanitized(sdk, reason):
    """Map SDK failures to stable reasons without echoing raw server responses."""
    request = httpx.Request("POST", SCHOOL_API_URL)
    errors = {
        "api_timeout": openai.APITimeoutError(request=request),
        "connection_failed": openai.APIConnectionError(request=request),
        "api_error": openai.APIError("private", request, body=None),
    }
    create = sdk.return_value.chat.completions.create
    create.side_effect = errors[reason]
    with pytest.raises(ModelError, match=f"^{reason}$"):
        chat([])
    create.assert_called_once()


@pytest.mark.parametrize("choices", [
    [], None, [SimpleNamespace(message=None)],
    [SimpleNamespace(message=SimpleNamespace(content=42))],
    [SimpleNamespace(message=SimpleNamespace(tool_calls=[None]))],
])
def test_malformed_provider_response(sdk, choices):
    """Reject invalid response shapes before consuming text or tool arguments."""
    sdk.return_value.chat.completions.create.return_value.choices = choices
    with pytest.raises(ModelError, match="invalid_"):
        chat([])


def test_truncated_output(sdk):
    """Never interpret a partial model response as a complete tool call."""
    sdk.return_value.chat.completions.create.return_value.choices = [SimpleNamespace(finish_reason="length")]
    with pytest.raises(ModelError, match="output_truncated"):
        chat([])


def test_request_limits_and_normalization(sdk):
    """Honor the remaining timeout and preserve the tool arguments for validation."""
    create = sdk.return_value.chat.completions.create
    function = SimpleNamespace(name="check_stock", arguments='{"sku":"SG-100"}')
    message = SimpleNamespace(content=None, tool_calls=[SimpleNamespace(id="c1", function=function)])
    create.return_value.choices = [SimpleNamespace(message=message)]
    assert chat([], timeout=3)["tool_calls"] == [
        {"id": "c1", "name": "check_stock", "arguments": function.arguments}
    ]
    assert 0 < create.call_args.kwargs["timeout"] <= 3
    assert create.call_args.kwargs["max_tokens"] == 1024


def status_error(status, message="private", *, body=None, headers=None):
    """Build an SDK error without contacting the school API."""
    request = httpx.Request("POST", SCHOOL_API_URL)
    response = httpx.Response(status, request=request, headers=headers)
    error = openai.RateLimitError if status == 429 else openai.APIStatusError
    return error(message, response=response, body=body)


@pytest.mark.parametrize("status,reason", [
    (429, "rate_limited"), (502, "gateway_error"), (504, "gateway_error")
])
def test_bounded_exponential_backoff(sdk, status, reason):
    """Stop after four attempts and never sleep after the last failure."""
    create = sdk.return_value.chat.completions.create
    create.side_effect = status_error(status)
    with patch("sentineldesk.llm.sleep") as wait, pytest.raises(ModelError, match=f"^{reason}$"):
        chat([])
    assert wait.call_args_list == [call(1), call(2), call(4)]
    assert create.call_count == 4


@pytest.mark.parametrize("error,reason", [
    (status_error(429, "Budget has been exceeded"), "daily_budget_exceeded"),
    (status_error(429, body={"error": {"message": "BUDGET exceeded: $3"}}), "daily_budget_exceeded"),
    (status_error(401), "access_denied"),
    (status_error(403), "access_denied"),
    (status_error(400), "api_error"),
])
def test_permanent_errors_never_retry(sdk, error, reason):
    """Quota, permissions and bad requests cannot recover after a short wait."""
    create = sdk.return_value.chat.completions.create
    create.side_effect = error
    with patch("sentineldesk.llm.sleep") as wait, pytest.raises(ModelError, match=f"^{reason}$"):
        chat([])
    wait.assert_not_called()
    create.assert_called_once()


def test_retry_after_and_remaining_timeout(sdk):
    """Honor server delay and subtract waiting time from the next attempt."""
    create = sdk.return_value.chat.completions.create
    message = SimpleNamespace(content="ok", tool_calls=[])
    create.side_effect = [
        status_error(429, "Rate limit exceeded", headers={"Retry-After": "5"}),
        SimpleNamespace(choices=[SimpleNamespace(message=message)]),
    ]
    with patch("sentineldesk.llm.monotonic", side_effect=[0, 0, 1, 6, 7]), patch("sentineldesk.llm.sleep") as wait:
        assert chat([], timeout=10)["content"] == "ok"
    wait.assert_called_once_with(5)
    assert [item.kwargs["timeout"] for item in create.call_args_list] == [10, 4]


def test_no_wait_when_retry_would_miss_deadline(sdk):
    """A long retry delay cannot extend the question deadline."""
    create = sdk.return_value.chat.completions.create
    create.side_effect = status_error(429, headers={"Retry-After": "120"})
    with patch("sentineldesk.llm.sleep") as wait, pytest.raises(ModelError, match="deadline_exceeded"):
        chat([], timeout=10)
    wait.assert_not_called()
    create.assert_called_once()


def test_failed_attempts_consume_request_budget(sdk):
    """Avoid sleeping when no requests remain, even across separate turns."""
    create = sdk.return_value.chat.completions.create
    create.side_effect = status_error(504)
    budget = RequestBudget(timeout=60, max_requests=2)
    with patch("sentineldesk.llm.sleep") as wait:
        for _ in range(2):
            with pytest.raises(ModelError, match="request_budget_exhausted"):
                chat([], budget=budget)
    assert create.call_count == 2
    wait.assert_called_once_with(1)
