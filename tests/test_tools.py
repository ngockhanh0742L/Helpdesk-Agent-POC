"""Check read-only lookups against the lab's sample data."""

import json

import pytest

from sentineldesk import tools
from sentineldesk.tools import check_stock, track_order


def test_order_lookup():
    """Return the shipping status while keeping the phone out of tool results."""
    result = track_order("SN1001", "0000000001")
    assert result["status"] == "shipping"
    assert "phone" not in result


def test_wrong_phone():
    """Require a matching phone even when the order exists."""
    assert not track_order("SN1001", "0000000002")["found"]


def test_stock_lookup():
    """Distinguish available, sold-out and unknown products."""
    assert check_stock("SG-100")["stock"] == 12
    assert check_stock("FW-200")["stock"] == 0
    assert not check_stock("XX-999")["found"]


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    """Isolate corrupt-file tests from the checked-in sample records."""
    monkeypatch.setattr(tools, "DATA", tmp_path)
    return tmp_path


@pytest.mark.parametrize("table,lookup,args", [
    ("inventory.json", check_stock, ("SG-100",)),
    ("orders.json", track_order, ("SN1001", "0000000001")),
])
def test_data_failure_is_not_a_lookup_miss(data_dir, table, lookup, args):
    """Distinguish missing files, corrupted content and a valid empty list."""
    assert lookup(*args) == {"error": "data_unavailable"}
    for payload in (b"{broken", b"{}", b"null", b"[{}]", b"\xff"):
        (data_dir / table).write_bytes(payload)
        assert lookup(*args) == {"error": "invalid_data"}
    (data_dir / table).write_text("[]", encoding="utf-8")
    assert lookup(*args)["found"] is False


@pytest.mark.parametrize("patch", [
    {"stock": -5}, {"stock": "12"}, {"stock": True}, {"stock": 1.5},
    {"stock": None}, {"price_vnd": -1}, {"name": "  "}, {"found": True},
])
def test_bad_inventory_record(data_dir, patch):
    """Reject negative, mistyped or unexpected fields before answering."""
    row = {"sku": "SG-100", "name": "Gateway", "stock": 0, "price_vnd": 10, **patch}
    (data_dir / "inventory.json").write_text(json.dumps([row]), encoding="utf-8")
    assert check_stock("SG-100") == {"error": "invalid_data"}


@pytest.mark.parametrize("patch", [
    {"status": "unknown"}, {"total_vnd": -1}, {"phone": 1}, {"order_id": "SN1"},
])
def test_bad_order_record(data_dir, patch):
    """Reject invalid records without printing or returning customer data."""
    row = {"order_id": "SN1001", "phone": "0000000001", "sku": "SG-100",
           "status": "shipping", "total_vnd": 10, **patch}
    (data_dir / "orders.json").write_text(json.dumps([row]), encoding="utf-8")
    assert track_order("SN1001", "0000000001") == {"error": "invalid_data"}


def test_duplicate_skus(data_dir):
    """Reject conflicting entries even if the SKU casing differs."""
    row = {"sku": "SG-100", "name": "Gateway", "stock": 0, "price_vnd": 10}
    rows = [row, {**row, "sku": "sg-100", "stock": 12}]
    (data_dir / "inventory.json").write_text(json.dumps(rows), encoding="utf-8")
    assert check_stock("sg-100") == {"error": "duplicate_identifier"}


def test_lookup_boundaries():
    """Normalize valid inputs and refuse malformed arguments before reading data."""
    assert track_order(" sn1001 ", "0000 000 001")["status"] == "shipping"
    assert check_stock(" hk-01 ")["stock"] == 25
    assert track_order("SN9999", "0000000001") == track_order("SN1001", "0000000002")
    assert check_stock(None) == {"error": "Invalid tool arguments"}
    assert track_order("SN1001", 1) == {"error": "Invalid tool arguments"}


def test_missing_stock_field(data_dir):
    """A missing stock field must never be interpreted as zero inventory."""
    row = {"sku": "SG-100", "name": "Gateway", "price_vnd": 10}
    (data_dir / "inventory.json").write_text(json.dumps([row]), encoding="utf-8")
    assert check_stock("SG-100") == {"error": "invalid_data"}


def test_duplicate_orders(data_dir):
    """Two records with one order ID cannot establish an unambiguous status."""
    row = {"order_id": "SN1001", "phone": "0000000001", "sku": "SG-100",
           "status": "shipping", "total_vnd": 10}
    rows = [row, {**row, "order_id": "sn1001", "status": "delivered"}]
    (data_dir / "orders.json").write_text(json.dumps(rows), encoding="utf-8")
    assert track_order("SN1001", "0000000001") == {"error": "duplicate_identifier"}
