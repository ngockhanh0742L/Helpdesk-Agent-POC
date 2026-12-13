"""Classify a customer request and verify the extracted identifiers."""

import re

from .llm import ModelError, chat
from .schemas import IntentClassification, normalize_phone

MAX_QUESTION_CHARS = 2000
# Match whole sequences before removing separators. A longer number cannot
# contribute just its first ten digits to an order lookup.
PHONE_SEQUENCE = re.compile(r"(?<!\w)[0-9](?:[ .-]*[0-9])*(?!\w)")


def classify_intent(question: str, model=chat) -> IntentClassification:
    """Extract one intent and check each identifier against the original question.

    Args:
        question: The customer's original message.
        model: A chat callable that accepts a JSON schema, replaceable in tests.

    Raises:
        ValueError: Invalid input or two failed classification attempts.
        ModelError: The model server could not complete the request.
    """
    if not isinstance(question, str) or not question.strip() or len(question) > MAX_QUESTION_CHARS:
        raise ValueError("Expected a nonempty question of at most 2000 characters")
    phones = {normalize_phone(number) for number in PHONE_SEQUENCE.findall(question)}
    messages = [
        {"role": "system", "content": (
            "Classify the main request for a security equipment retailer. "
            "track_order: delivery status; check_stock: availability; "
            "technical_support: device help; return_request: returns; "
            "refund_request: refunds; other: unrelated. Extract only order IDs "
            "and phone numbers explicitly present in the text; null if absent. "
            "Return phone numbers as ten digits without spaces, dots or hyphens. "
            "Return JSON matching the schema."
        )},
        {"role": "user", "content": question},
    ]
    schema = IntentClassification.model_json_schema()
    for attempt in range(2):
        reply = model(messages, json_schema=schema)
        raw = reply.get("content") if isinstance(reply, dict) else None
        if not isinstance(raw, str):
            raw = ""
        try:
            result = IntentClassification.model_validate_json(raw)
            # Boundaries prevent a partial match such as SN1001 inside SN10012.
            if result.order_id and not re.search(
                rf"(?<!\w){re.escape(result.order_id)}(?!\w)", question, re.I
            ):
                raise ValueError("Order ID not supplied by user")
            if result.phone and result.phone not in phones:
                raise ValueError("Phone not supplied by user")
            return result
        except ValueError as exc:
            # Pydantic validation errors and the identifier checks share one retry.
            if attempt == 1:
                raise ValueError("Intent classification failed after two attempts") from exc
            messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "Validation failed. Return valid JSON using only identifiers in the original request."},
            ])


if __name__ == "__main__":
    try:
        result = classify_intent("Đơn SN1001, số điện thoại 0000000001 giao chưa?")
        print(result.model_dump_json(indent=2))
    except (ModelError, ValueError) as exc:
        raise SystemExit(f"STOPPED: {exc}") from None
