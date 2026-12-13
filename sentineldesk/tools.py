"""Read-only lookups with separate validation for tool inputs and stored records."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from .schemas import OrderId, Phone

DATA = Path(__file__).resolve().parents[1] / "data"
SKU_PATTERN = r"[A-Za-z]{2}-[0-9]{2,3}"
Sku = Annotated[str, Field(pattern=rf"^{SKU_PATTERN}$")]


class OrderArgs(BaseModel):
    """Require both customer identifiers, keeping phone numbers as strings."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    order_id: OrderId
    phone: Phone


class StockArgs(BaseModel):
    """Accept one SKU in the same format parsed from the question."""

    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    sku: Sku


class Order(OrderArgs):
    """Validate all order fields before reporting a delivery status."""

    sku: Sku
    status: Literal["shipping", "delivered"]
    total_vnd: int = Field(ge=0)


class InventoryItem(StockArgs):
    """Distinguish zero stock from malformed quantities and negative prices."""

    name: str = Field(min_length=1)
    stock: int = Field(ge=0)
    price_vnd: int = Field(ge=0)


class DataError(Exception):
    """Signal an unreliable data source without exposing file contents or paths."""


# Only these two local files can be queried. Each has a unique lookup key.
TABLES = {
    "orders.json": (TypeAdapter(list[Order]), "order_id"),
    "inventory.json": (TypeAdapter(list[InventoryItem]), "sku"),
}


def load_data(filename: str) -> dict[str, BaseModel]:
    """Validate a whole table and index it by its case-insensitive identifier.

    Raises:
        DataError: The file cannot be read or contains invalid or ambiguous data.
    """
    adapter, field = TABLES[filename]
    try:
        raw = (DATA / filename).read_bytes()
    except OSError:
        raise DataError("data_unavailable") from None
    try:
        rows = adapter.validate_json(raw, strict=True)
    except ValidationError:
        raise DataError("invalid_data") from None

    records = {getattr(row, field).upper(): row for row in rows}
    if len(records) != len(rows):
        # Never silently select the first of two conflicting records.
        raise DataError("duplicate_identifier")
    return records


def track_order(order_id: str, phone: str) -> dict:
    """Check both identifiers and omit the phone from every successful result."""
    try:
        args = OrderArgs(order_id=order_id, phone=phone)
        order = load_data("orders.json").get(args.order_id.upper())
    except ValidationError:
        return {"error": "Invalid tool arguments"}
    except DataError as exc:
        return {"error": str(exc)}
    if order is None or order.phone != args.phone:
        # A wrong phone and an unknown order give the same response.
        return {"found": False, "error": "Order not found or details do not match"}
    return {"found": True, **order.model_dump(exclude={"phone"})}


def check_stock(sku: str) -> dict:
    """Return validated stock or a distinct lookup miss or data error."""
    try:
        args = StockArgs(sku=sku)
        item = load_data("inventory.json").get(args.sku.upper())
    except ValidationError:
        return {"error": "Invalid tool arguments"}
    except DataError as exc:
        return {"error": str(exc)}
    if item is None:
        return {"found": False, "error": "Product not found"}
    return {"found": True, **item.model_dump()}


TOOLS = {"track_order": (track_order, OrderArgs), "check_stock": (check_stock, StockArgs)}


def tool_schema(name: str, description: str, args_model: type[BaseModel]) -> dict:
    """Use the runtime input validator as the model's tool schema."""
    return {"type": "function", "function": {
        "name": name, "description": description, "parameters": args_model.model_json_schema(),
    }}


SCHEMAS = [
    tool_schema("track_order", "Look up an order with its ID and customer-supplied phone.", OrderArgs),
    tool_schema("check_stock", "Check one product by SKU, e.g. SG-100 or HK-01.", StockArgs),
]
