"""Structured output shared by the classifier and the agent loop."""

import re
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field


def normalize_phone(value: object) -> object:
    """Strip common phone separators while preserving leading zeroes and strict types."""
    if isinstance(value, str):
        return re.sub(r"[ .-]", "", value)
    return value


OrderId = Annotated[str, Field(pattern=r"^[Ss][Nn][0-9]{4}$")]
Phone = Annotated[str, Field(pattern=r"^[0-9]{10}$"), BeforeValidator(normalize_phone)]


class IntentClassification(BaseModel):
    """Represent one primary intent and the identifiers provided by the customer."""

    model_config = ConfigDict(extra="forbid", strict=True)
    intent: Literal[
        "track_order", "check_stock", "technical_support",
        "return_request", "refund_request", "other",
    ]
    # Require both keys in the response even when the customer omits their values.
    order_id: OrderId | None = Field(description="Order ID in the user text, or null")
    # A string preserves leading zeroes in phone numbers.
    phone: Phone | None = Field(description="Ten phone digits from the user text, or null")
