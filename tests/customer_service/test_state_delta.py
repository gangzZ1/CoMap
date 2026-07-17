from __future__ import annotations

import pytest

from customer_service.state_delta import compute_business_delta


class TestComputeBusinessDelta:
    def test_no_change(self):
        before = {"order_status": "shipped", "payment_status": "paid"}
        after = {"order_status": "shipped", "payment_status": "paid"}
        delta = compute_business_delta(before, after)
        assert delta == {}

    def test_simple_change(self):
        before = {"order_status": "shipped", "payment_status": "paid"}
        after = {"order_status": "cancelled", "payment_status": "paid"}
        delta = compute_business_delta(before, after)
        assert "order_status" in delta
        assert delta["order_status"]["before"] == "shipped"
        assert delta["order_status"]["after"] == "cancelled"
        assert "payment_status" not in delta

    def test_multiple_changes(self):
        before = {"order_status": "pending", "refund_status": "not_started"}
        after = {"order_status": "cancelled", "refund_status": "issued"}
        delta = compute_business_delta(before, after)
        assert len(delta) == 2

    def test_new_field(self):
        before = {"order_status": "shipped"}
        after = {"order_status": "shipped", "refund_status": "issued"}
        delta = compute_business_delta(before, after)
        assert "refund_status" in delta
        assert delta["refund_status"]["before"] is None
        assert delta["refund_status"]["after"] == "issued"

    def test_empty_dicts(self):
        delta = compute_business_delta({}, {})
        assert delta == {}

    def test_none_value_change(self):
        before = {"return_eligible": None}
        after = {"return_eligible": True}
        delta = compute_business_delta(before, after)
        assert "return_eligible" in delta
