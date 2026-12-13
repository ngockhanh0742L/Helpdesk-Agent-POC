"""Connect to the FIT-HCMUS model server through the OpenAI Python SDK."""

import os
from functools import lru_cache
from pathlib import Path
from time import monotonic, sleep

from dotenv import load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

load_dotenv(Path(__file__).resolve().parents[1] / ".env")
SCHOOL_API_URL = "https://api-fit.hcmus.edu.vn/v1"
MODEL = os.getenv("DEMO_MODEL", "Qwen-27B")
REQUEST_TIMEOUT = 30
MAX_OUTPUT_TOKENS = 1024
RETRY_DELAYS = (1, 2, 4)


class ModelError(RuntimeError):
    """A controlled failure safe to show without exposing SDK request details."""


class RequestBudget:
    """Share the deadline and physical API request count across one question."""

    def __init__(self, timeout: float, max_requests: int = 8):
        """Start a fresh budget for this run, independent of the cached client."""
        self.deadline = monotonic() + timeout
        self.requests_left = max_requests

    def remaining(self) -> float:
        """Return seconds left, rejecting work after the deadline."""
        seconds = self.deadline - monotonic()
        if seconds <= 0:
            raise ModelError("deadline_exceeded")
        return seconds

    def reserve(self) -> float:
        """Charge one attempt before sending it, including retries that may fail."""
        seconds = self.remaining()
        if self.requests_left <= 0:
            raise ModelError("request_budget_exhausted")
        self.requests_left -= 1
        return min(REQUEST_TIMEOUT, seconds)


@lru_cache
def get_client():
    """Build and cache a client after validating the school endpoint and API key.

    Raises:
        ModelError: The endpoint is missing or unexpected, or the key is unset.
    """
    from openai import OpenAI

    # The SDK also reads shell variables. Check the destination before passing the key.
    endpoint = os.getenv("OPENAI_BASE_URL", "").strip().rstrip("/")
    if endpoint != SCHOOL_API_URL:
        raise ModelError(f"Set OPENAI_BASE_URL to {SCHOOL_API_URL} in .env.")
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key or key.lower() == "your_school_api_key":
        raise ModelError("Set OPENAI_API_KEY to your FIT-HCMUS key in .env.")
    # Keep retries in one place so SDK retries cannot bypass the request budget.
    return OpenAI(api_key=key, base_url=SCHOOL_API_URL, timeout=REQUEST_TIMEOUT, max_retries=0)


def _status_reason(exc: APIStatusError) -> str:
    """Distinguish the Moodle key's daily quota from temporary rate limiting."""
    if exc.status_code == 429:
        # The gateway can put its explanation in the message or the JSON body.
        detail = f"{exc.message} {exc.body}".casefold()
        if "budget" in detail and "exceed" in detail:
            return "daily_budget_exceeded"
        return "rate_limited"
    if exc.status_code in (401, 403):
        return "access_denied"
    if exc.status_code in (502, 504):
        return "gateway_error"
    return "api_error"


def _complete(messages, options: dict, budget: RequestBudget):
    """Retry transient FIT-HCMUS errors while there is time and quota to do so."""
    client = get_client()
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL, messages=messages, temperature=0, max_tokens=MAX_OUTPUT_TOKENS,
                timeout=budget.reserve(), **options
            )
            budget.remaining()
            return response
        except APIStatusError as exc:
            reason = _status_reason(exc)
            if reason not in {"rate_limited", "gateway_error"} or attempt == len(RETRY_DELAYS):
                raise ModelError(reason) from None
            if budget.requests_left <= 0:
                raise ModelError("request_budget_exhausted") from None
            delay = RETRY_DELAYS[attempt]
            # Respect a longer server-specified delay in seconds.
            retry_after = exc.response.headers.get("retry-after", "").strip()
            if retry_after.isascii() and retry_after.isdigit():
                delay = max(delay, float(retry_after))
            if delay >= budget.remaining():
                raise ModelError("deadline_exceeded") from None
            sleep(delay)
        except (APITimeoutError, TimeoutError):
            raise ModelError("api_timeout") from None
        except APIConnectionError:
            raise ModelError("connection_failed") from None
        except APIError:
            raise ModelError("api_error") from None


def chat(messages, *, tools=None, json_schema=None, timeout=REQUEST_TIMEOUT, budget=None) -> dict:
    """Run one model turn and return its text and proposed tool calls.

    The classifier supplies a JSON schema. The agent loop supplies tool definitions.
    Tool arguments stay encoded until the agent validates them.
    A shared budget covers the whole run. Standalone calls use their own timeout.
    """
    options = {}
    if tools:
        options["tools"] = tools
    if json_schema:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "intent", "schema": json_schema, "strict": True},
        }
    response = _complete(messages, options, budget or RequestBudget(timeout))

    choices = getattr(response, "choices", None)
    if not isinstance(choices, list) or not choices:
        raise ModelError("invalid_model_response")
    if getattr(choices[0], "finish_reason", None) == "length":
        raise ModelError("output_truncated")
    reply = getattr(choices[0], "message", None)
    if reply is None:
        raise ModelError("invalid_model_response")
    content = getattr(reply, "content", None)
    calls = getattr(reply, "tool_calls", None)
    if (content is not None and not isinstance(content, str)) or (
        calls is not None and not isinstance(calls, list)
    ):
        raise ModelError("invalid_model_response")
    normalized = []
    for call in calls or []:
        function = getattr(call, "function", None)
        fields = {
            "id": getattr(call, "id", None),
            "name": getattr(function, "name", None),
            "arguments": getattr(function, "arguments", None),
        }
        if not all(isinstance(value, str) and value.strip() for value in fields.values()):
            raise ModelError("invalid_tool_call")
        normalized.append(fields)
    return {
        "content": content,
        "tool_calls": normalized,
    }
