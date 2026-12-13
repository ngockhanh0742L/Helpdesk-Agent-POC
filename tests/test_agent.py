"""Test the agent loop with scripted model turns and real JSON lookups."""

import json
from unittest.mock import Mock, patch

import httpx
import openai
import pytest

from sentineldesk import tools

from sentineldesk.agent import execute_tool, run
from sentineldesk.schemas import IntentClassification


def response(content=None, calls=None):
    """Build a normalized chat response with optional tool calls."""
    return {"content": content, "tool_calls": calls or []}


def call(sku):
    """Simulate a stock tool call with JSON-encoded arguments."""
    return {"id": "c1", "name": "check_stock", "arguments": json.dumps({"sku": sku})}


def scripted(*replies, intent="check_stock", order_id=None, phone=None):
    """Return a model that classifies once and then plays back the supplied turns."""
    items = iter(replies)

    def model(messages, **kwargs):
        """Respond to the schema request or verify which tool the agent offered."""
        if kwargs.get("json_schema"):
            return response(json.dumps({"intent": intent, "order_id": order_id, "phone": phone}))
        assert [s["function"]["name"] for s in kwargs["tools"]] == [intent]
        return next(items)

    return model


def test_normal_completion():
    """Finish after a successful lookup and a final model turn."""
    model = scripted(response(calls=[call("SG-100")]), response("Còn 12 thiết bị."))
    assert run("SG-100 còn hàng không?", model=model).startswith("DONE:")


def test_loop_detection():
    """Count case variations of one SKU as the same repeated call."""
    model = scripted(response(calls=[call("SG-100")]), response(calls=[call("sg-100")]), response(calls=[call("SG-100")]))
    assert "loop_detected" in run("SG-100", model=model)


def test_step_budget():
    """Stop before another model turn when the step budget is exhausted."""
    model = scripted(response(calls=[call("SG-100")]))
    assert "step_budget_exhausted" in run("SG-100 FW-200", model=model, max_steps=1)


def test_tool_budget():
    """Enforce the call limit even within a single model turn."""
    model = scripted(response(calls=[call("SG-100"), call("FW-200")]))
    assert "tool_budget_exhausted" in run("SG-100", model=model, max_tool_calls=1)


def test_allowlist_and_arguments():
    """Reject unknown tools, malformed arguments and mismatched intents."""
    intent = IntentClassification(intent="check_stock", order_id=None, phone=None)
    assert "error" in execute_tool("delete_order", {}, intent)
    assert "error" in execute_tool("check_stock", {"sku": 123}, intent)
    assert "error" in execute_tool("track_order", {"order_id": "SN1001", "phone": "0000000001"}, intent)


def test_rejects_stock_claim_without_lookup():
    """Prevent an unsupported stock claim from reaching the customer."""
    model = scripted(response("FW-200 còn 99 cái."))
    assert "incomplete_lookup" in run("FW-200 còn hàng không?", model=model)


def test_requires_every_requested_sku():
    """Treat a partial multi-product lookup as incomplete."""
    model = scripted(response(calls=[call("SG-100")]), response("Cả hai đều còn hàng."))
    assert "incomplete_lookup" in run("SG-100 và FW-200", model=model)


def test_stock_answer_uses_results_in_customer_order():
    """Use the stored quantities and preserve the order of the original request."""
    model = scripted(
        response(calls=[call("FW-200")]),
        response(calls=[call("sg-100")]),
        response("Cả hai còn 99 cái."),
    )
    assert run("SG-100 và FW-200 còn hàng không?", model=model) == (
        "DONE: SG-100 còn 12 thiết bị. FW-200 đã hết hàng."
    )


def test_order_answer_uses_matching_record(capsys):
    """Report matching and missing orders without logging the phone number."""
    for order_id, expected in [("SN1001", "đang giao"), ("SN9999", "Không tìm thấy")]:
        args = {"order_id": order_id, "phone": "0000000001"}
        lookup = {"id": "c1", "name": "track_order", "arguments": json.dumps(args)}
        model = scripted(response(calls=[lookup]), response("Đã giao."), intent="track_order", **args)
        answer = run(f"Đơn {order_id}, số điện thoại 0000000001 giao chưa?", model=model)
        assert expected in answer
        assert "0000000001" not in answer + capsys.readouterr().out


def test_missing_identifiers_and_deferred_intents_skip_tools():
    """Resolve clarification and referral cases without entering the tool loop."""
    assert "số điện thoại" in run("Đơn SN1001?", model=scripted(intent="track_order", order_id="SN1001"))
    assert "mã sản phẩm" in run("Còn hàng không?", model=scripted())
    assert "nhân viên" in run("Tôi muốn trả hàng.", model=scripted(intent="return_request"))


def test_order_intent_cannot_use_inventory_tool():
    """Reject a valid stock call during an order lookup."""
    intent = IntentClassification(intent="track_order", order_id="SN1001", phone="0000000001")
    assert "error" in execute_tool("check_stock", {"sku": "SG-100"}, intent)


def test_last_step_can_finish_with_all_results():
    """Use the last allowed observation instead of asking for a seventh turn."""
    skus = ["SG-100", "FW-200", "HK-01", "EG-300", "XX-01", "XX-02"]
    model = scripted(*(response(calls=[call(sku)]) for sku in skus))
    result = run(" ".join(skus), model=model)
    assert result.startswith("DONE:") and all(sku in result for sku in skus)


def test_budget_upper_bound():
    """Allow two classification attempts, six model turns and eight actual lookups."""
    skus = [f"SG-{i}" for i in range(100, 108)]
    groups = [skus[:2], skus[2:4], skus[4:5], skus[5:6], skus[6:]]
    model = Mock(side_effect=[
        response("bad JSON"),
        response(json.dumps({"intent": "check_stock", "order_id": None, "phone": None})),
        *(response(calls=[dict(call(sku), id=sku) for sku in group]) for group in groups),
        response("ok"),
    ])
    with patch.object(tools, "load_data", wraps=tools.load_data) as read:
        assert run(" ".join(skus), model=model).startswith("DONE:")
        assert read.call_count == 8
    assert model.call_count == 8


def test_too_many_products():
    """Reject an impossible batch before spending any tool calls."""
    skus = " ".join(f"SG-{i}" for i in range(100, 109))
    assert "tool_budget_exhausted" in run(skus, model=scripted())


@pytest.mark.parametrize("question", [" ", "x" * 2001])
def test_invalid_input_never_calls_model(question):
    """Reject oversized and blank requests before classification."""
    model = Mock()
    assert "invalid_input" in run(question, model=model)
    model.assert_not_called()


@pytest.mark.parametrize("options", [
    {"max_steps": 0}, {"max_tool_calls": -1}, {"max_repeats": 1.5},
    {"timeout_seconds": 0}, {"timeout_seconds": float("nan")},
])
def test_invalid_limits(options):
    """Fail fast on programming errors before making any requests."""
    with pytest.raises(ValueError):
        run("SG-100", model=Mock(), **options)


def test_classification_and_loop_share_deadline():
    """Consume the time budget in the first turn without waiting in real time."""
    model = Mock(wraps=scripted(response(calls=[call("SG-100")])))
    with patch("sentineldesk.llm.monotonic", side_effect=[0, 0, 1, 2, 61]):
        assert "deadline_exceeded" in run("SG-100", model=model)
    assert model.call_count == 2


@pytest.mark.parametrize("during_loop", [False, True])
def test_sdk_timeout_returns_stop_reason(during_loop):
    """Handle SDK failure in either phase using only a simulated server."""
    error = openai.APITimeoutError(request=httpx.Request("POST", "https://example.org"))
    with patch("sentineldesk.llm.get_client") as client:
        create = client.return_value.chat.completions.create
        reply = Mock()
        reply.content = json.dumps({"intent": "check_stock", "order_id": None, "phone": None})
        reply.tool_calls = []
        ok = Mock(choices=[Mock(message=reply)])
        create.side_effect = [ok, error] if during_loop else [error]
        assert "api_timeout" in run("SG-100")
        assert create.call_count == 1 + int(during_loop)


def test_data_failure_stops_without_retry(tmp_path, monkeypatch):
    """A missing or malformed file is a service failure, not a missing SKU."""
    monkeypatch.setattr(tools, "DATA", tmp_path)
    assert "data_unavailable" in run("SG-100", model=scripted(response(calls=[call("SG-100")])))
    (tmp_path / "inventory.json").write_text('[{"sku":"SG-100","stock":-5}]', encoding="utf-8")
    assert "invalid_data" in run("SG-100", model=scripted(response(calls=[call("SG-100")])))


@pytest.mark.parametrize("reply,reason", [
    ({}, "invalid_model_response"),
    (response(" "), "empty_response"),
    (response(calls=[{}]), "invalid_tool_call"),
    (response(calls=[dict(call("SG-100"), arguments="[]")]), "invalid_tool_json"),
])
def test_malformed_turn(reply, reason):
    """Refuse malformed messages without looking up data or fabricating a reply."""
    assert reason in run("SG-100", model=scripted(reply))


@pytest.mark.parametrize("failures,expected,attempts", [
    (1, "DONE: SG-100 còn 12 thiết bị.", 5),
    (3, "STOPPED: request_budget_exhausted", 8),
])
def test_retries_share_budget_across_phases(failures, expected, attempts):
    """Exercise the SDK over mock HTTP without letting retries add a ninth request."""
    calls = []
    intent = {"intent": "check_stock", "order_id": None, "phone": None}
    lookup = {"id": "c1", "type": "function", "function": {
        "name": "check_stock", "arguments": '{"sku": "SG-100"}',
    }}

    def respond(request):
        """Rate-limit classification and simulate gateway failure during tool selection."""
        payload = json.loads(request.content)
        calls.append(payload)
        if "response_format" in payload:
            if len(calls) <= failures:
                return httpx.Response(429, json={"error": {"message": "Rate limit exceeded"}})
            message = {"content": json.dumps(intent)}
        elif payload["messages"][-1]["role"] == "tool":
            message = {"content": "ok"}
        elif len(calls) <= 2 * failures + 1:
            return httpx.Response(504, text="Gateway Timeout")
        else:
            message = {"content": None, "tool_calls": [lookup]}
        choice = {"index": 0, "message": {"role": "assistant", **message}, "finish_reason": "stop"}
        return httpx.Response(200, json={"id": "demo", "object": "chat.completion",
                                        "created": 0, "model": "Qwen-27B", "choices": [choice]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client = openai.OpenAI(api_key="test", base_url="https://example.org/v1",
                               max_retries=0, http_client=http)
        with patch("sentineldesk.llm.get_client", return_value=client), patch("sentineldesk.llm.sleep") as wait:
            assert run("SG-100 còn hàng không?").startswith(expected)
    assert len(calls) == attempts
    assert wait.call_count == 2 * failures


def test_moodle_daily_quota_stops_immediately():
    """Surface the reset time and avoid retrying a depleted class key."""
    request = httpx.Request("POST", "https://example.org")
    error = openai.RateLimitError("Budget has been exceeded",
                                  response=httpx.Response(429, request=request), body=None)
    with patch("sentineldesk.llm.get_client") as client:
        create = client.return_value.chat.completions.create
        create.side_effect = error
        result = run("SG-100")
        assert result.startswith("STOPPED: daily_budget_exceeded")
        assert "07:00" in result
        create.assert_called_once()
