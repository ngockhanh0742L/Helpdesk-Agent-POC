"""Exercise intent validation with scripted model replies."""

import json

import pytest
from pydantic import ValidationError

from sentineldesk.classifier import classify_intent
from sentineldesk.schemas import IntentClassification


def test_schema_rejects_unknown_intent():
    """Keep the classifier within the supported list of intents."""
    with pytest.raises(ValidationError):
        IntentClassification(intent="delete_order", order_id=None, phone=None)


def test_classifier_retries_and_validates():
    """Recover when the first reply is malformed and the second is valid."""
    outputs = iter(["not JSON", json.dumps({"intent": "check_stock", "order_id": None, "phone": None})])
    result = classify_intent("SG-100 còn hàng không?", model=lambda *a, **k: {"content": next(outputs), "tool_calls": []})
    assert result.intent == "check_stock"


def test_invented_identifiers_rejected():
    """Reject valid-looking identifiers absent from the customer's question."""
    raw = json.dumps({"intent": "track_order", "order_id": "SN1001", "phone": "0000000001"})
    with pytest.raises(ValueError):
        classify_intent("Đơn hàng của tôi ở đâu?", model=lambda *a, **k: {"content": raw, "tool_calls": []})


@pytest.mark.parametrize("question", ["SN10012 0000000001", "SN1001 00000000012"])
def test_partial_identifiers_rejected(question):
    """Disallow a shorter order ID or phone extracted from a longer one."""
    raw = json.dumps({"intent": "track_order", "order_id": "SN1001", "phone": "0000000001"})
    with pytest.raises(ValueError, match="two attempts"):
        classify_intent(question, model=lambda *a, **k: {"content": raw})


@pytest.mark.parametrize("phone", ["0000 000 001", "0000.000.001", "0000-000-001"])
def test_formatted_phone(phone):
    """Match formatted input whether the model keeps or removes separators."""
    for extracted in (phone, "0000000001"):
        raw = json.dumps({"intent": "track_order", "order_id": "SN1001", "phone": extracted})
        result = classify_intent(f"sn1001 {phone}", model=lambda *a, **k: {"content": raw})
        assert result.phone == "0000000001"


@pytest.mark.parametrize("value", ["", "  ", "x" * 2001])
def test_rejects_bad_question_before_network(value):
    """Avoid model calls when the request is blank or too large."""
    with pytest.raises(ValueError):
        classify_intent(value, model=lambda *a, **k: pytest.fail("unexpected model call"))


def test_exact_question_limit_and_malformed_reply():
    """A question at the limit can recover from a malformed first reply."""
    raw = json.dumps({"intent": "other", "order_id": None, "phone": None})
    outputs = iter([{}, {"content": raw}])
    assert classify_intent("x" * 2000, model=lambda *a, **k: next(outputs)).intent == "other"


@pytest.mark.parametrize("phone", ["0000 000 001 2", "0000000001-2", "x0000000001"])
def test_rejects_phone_fragments(phone):
    """Formatting must never turn a substring of a longer number into a match."""
    raw = json.dumps({"intent": "track_order", "order_id": "SN1001", "phone": "0000000001"})
    with pytest.raises(ValueError):
        classify_intent(f"SN1001 {phone}", model=lambda *a, **k: {"content": raw})
