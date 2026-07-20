from __future__ import annotations

import pytest

from world_model.cross_space_consistency import (
    check_cross_space_consistency,
    compute_consistency_loss,
)


class TestCheckCrossSpaceConsistency:
    def test_identity_verified_but_belief_missing(self):
        violations = check_cross_space_consistency(
            business_state={"identity_verified": True},
            belief_state={"missing_slots": ["identity_verification"]},
            prediction={},
        )
        assert len(violations) == 1
        assert "identity_verified" in violations[0]

    def test_refund_issued_but_belief_pending(self):
        violations = check_cross_space_consistency(
            business_state={"refund_status": "issued"},
            belief_state={"unresolved_issues": ["pending refund"]},
            prediction={},
        )
        assert len(violations) == 1
        assert "Refund" in violations[0]

    def test_known_order_id_but_next_act_provide(self):
        violations = check_cross_space_consistency(
            business_state={},
            belief_state={"known_slots": {"order_id": "A1024"}},
            prediction={"next_user_act": "provide_order_id"},
        )
        assert len(violations) == 1
        assert "order_id" in violations[0]

    def test_cancel_success_but_delta_not_cancelled(self):
        violations = check_cross_space_consistency(
            business_state={},
            belief_state={},
            prediction={
                "tool_success_probability": 0.9,
                "business_state_delta": {"order_status": "shipped"},
                "candidate_action": {"tool_call": {"name": "cancel_order", "arguments": {}}},
            },
        )
        assert len(violations) == 1
        assert "cancel" in violations[0].lower()

    def test_tool_fail_with_delta_violation(self):
        violations = check_cross_space_consistency(
            business_state={},
            belief_state={},
            prediction={
                "tool_success_probability": 0.3,
                "business_state_delta": {"order_status": "cancelled"},
                "candidate_action": {"tool_call": {"name": "cancel_order", "arguments": {}}},
            },
        )
        assert len(violations) == 1
        assert "failure" in violations[0].lower() or "fail" in violations[0].lower()

    def test_no_violations(self):
        violations = check_cross_space_consistency(
            business_state={"identity_verified": False},
            belief_state={"missing_slots": [], "known_slots": {}},
            prediction={
                "tool_success_probability": 0.9,
                "business_state_delta": {"order_status": "cancelled"},
                "candidate_action": {"tool_call": {"name": "cancel_order", "arguments": {}}},
            },
        )
        assert violations == []

    def test_multiple_violations(self):
        violations = check_cross_space_consistency(
            business_state={"identity_verified": True, "refund_status": "issued"},
            belief_state={"missing_slots": ["identity_verification"], "unresolved_issues": ["refund pending"], "known_slots": {}},
            prediction={},
        )
        assert len(violations) == 2


class TestComputeConsistencyLoss:
    def test_zero_loss_no_violations(self):
        loss = compute_consistency_loss(
            business_state={},
            belief_state={"missing_slots": [], "known_slots": {}},
            prediction={},
        )
        assert loss == 0.0

    def test_loss_equals_violation_count(self):
        loss = compute_consistency_loss(
            business_state={"identity_verified": True, "refund_status": "issued"},
            belief_state={"missing_slots": ["identity_verification"], "unresolved_issues": ["refund pending"], "known_slots": {}},
            prediction={},
        )
        assert loss == 2.0

    def test_single_violation_loss(self):
        loss = compute_consistency_loss(
            business_state={"identity_verified": True},
            belief_state={"missing_slots": ["identity_verification"]},
            prediction={},
        )
        assert loss == 1.0
