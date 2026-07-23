from __future__ import annotations

import pytest

from world_model.cross_space_consistency import (
    check_cross_space_consistency,
    check_state_consistency,
    check_prediction_coherence,
    compute_consistency_loss,
)


# ============================================================================
# State consistency tests (Layer 1: Belief ↔ Business)
# ============================================================================

class TestStateConsistency:
    def test_identity_verified_but_belief_missing(self):
        violations = check_state_consistency(
            business_state={"identity_verified": True},
            belief_state={"missing_slots": ["identity_verification"]},
        )
        assert len(violations) == 1
        assert violations[0]["layer"] == "state"
        assert violations[0]["id"] == "state_identity_verified_vs_missing_slot"

    def test_refund_issued_but_unresolved(self):
        violations = check_state_consistency(
            business_state={"refund_status": "issued"},
            belief_state={
                "unresolved_issues": ["pending refund"],
                "known_slots": {"refund_status": "not_started"},
            },
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "state_refund_issued_but_unresolved"

    def test_cancel_on_shipped_order(self):
        violations = check_state_consistency(
            business_state={"order_status": "shipped"},
            belief_state={"intent": "cancel_order", "commitment": "accepted"},
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "state_cancel_on_shipped_order"

    def test_cancel_on_already_cancelled(self):
        violations = check_state_consistency(
            business_state={"order_status": "cancelled"},
            belief_state={"intent": "cancel_order"},
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "state_cancel_on_already_cancelled"

    def test_return_on_ineligible(self):
        violations = check_state_consistency(
            business_state={"return_eligible": False},
            belief_state={"intent": "return_order", "commitment": "accepted"},
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "state_return_on_ineligible"

    def test_return_eligible_not_in_known(self):
        violations = check_state_consistency(
            business_state={"return_eligible": True},
            belief_state={"intent": "return_order", "known_slots": {}},
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "state_return_eligible_but_not_in_known"

    def test_unverified_but_accepted(self):
        violations = check_state_consistency(
            business_state={"identity_verified": False},
            belief_state={"commitment": "accepted"},
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "state_unverified_but_accepted"

    def test_refunded_but_unresolved_payment(self):
        violations = check_state_consistency(
            business_state={"payment_status": "refunded"},
            belief_state={"unresolved_issues": ["where is my refund"]},
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "state_refunded_but_unresolved_payment"

    def test_multiple_state_violations(self):
        violations = check_state_consistency(
            business_state={
                "identity_verified": True,
                "refund_status": "issued",
                "order_status": "cancelled",
            },
            belief_state={
                "missing_slots": ["identity_verification"],
                "unresolved_issues": ["refund pending"],
                "intent": "cancel_order",
            },
        )
        assert len(violations) >= 2

    def test_no_state_violations_when_consistent(self):
        violations = check_state_consistency(
            business_state={
                "identity_verified": True,
                "order_status": "pending",
                "return_eligible": False,
            },
            belief_state={
                "missing_slots": [],
                "intent": "cancel_order",
                "commitment": "unknown",
                "known_slots": {"order_id": "A1024"},
            },
        )
        assert violations == []


# ============================================================================
# Prediction coherence tests (Layer 2: WM output internal logic)
# ============================================================================

class TestPredictionCoherence:
    def test_cancel_success_but_delta_not_cancelled(self):
        violations = check_prediction_coherence(
            prediction={
                "tool_success": True,
                "business_delta": {"order_status": "shipped"},
            },
            tool_name="cancel_order",
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "pred_cancel_success_requires_cancelled_delta"

    def test_tool_fail_with_write_delta(self):
        violations = check_prediction_coherence(
            prediction={
                "tool_success": False,
                "business_delta": {"order_status": "cancelled"},
            },
            tool_name="cancel_order",
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "pred_tool_fail_but_write_delta"

    def test_issue_refund_success_without_issued(self):
        violations = check_prediction_coherence(
            prediction={
                "tool_success": True,
                "business_delta": {"refund_status": "pending"},
            },
            tool_name="issue_refund",
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "pred_issue_refund_success_requires_issued"

    def test_known_order_id_but_next_act_provide(self):
        violations = check_prediction_coherence(
            prediction={"next_user_act": "provide_order_id"},
            belief_state={"known_slots": {"order_id": "A1024"}},
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "pred_known_slot_not_reprovided"

    def test_verify_success_without_identity_delta(self):
        violations = check_prediction_coherence(
            prediction={
                "tool_success": True,
                "business_delta": {},
            },
            tool_name="verify_customer",
        )
        assert len(violations) == 1
        assert violations[0]["id"] == "pred_verify_success_identity_must_be_known"

    def test_no_prediction_violations(self):
        violations = check_prediction_coherence(
            prediction={
                "tool_success": True,
                "business_delta": {"order_status": "cancelled"},
            },
            tool_name="cancel_order",
        )
        assert violations == []


# ============================================================================
# Combined check tests
# ============================================================================

class TestCrossSpaceConsistency:
    def test_no_violations(self):
        violations = check_cross_space_consistency(
            business_state={"identity_verified": False, "order_status": "pending"},
            belief_state={
                "missing_slots": [],
                "known_slots": {},
                "intent": "cancel_order",
                "commitment": "unknown",
            },
            prediction={
                "tool_success": True,
                "business_delta": {"order_status": "cancelled"},
                "candidate_action": {"tool_call": {"name": "cancel_order", "arguments": {}}},
            },
        )
        assert violations == []

    def test_both_layers_violations(self):
        violations = check_cross_space_consistency(
            business_state={"identity_verified": True, "refund_status": "issued"},
            belief_state={
                "missing_slots": ["identity_verification"],
                "unresolved_issues": ["refund pending"],
                "known_slots": {},
            },
            prediction={
                "tool_success": True,
                "business_delta": {"order_status": "shipped"},
                "candidate_action": {"tool_call": {"name": "cancel_order", "arguments": {}}},
            },
        )
        state_v = [v for v in violations if v["layer"] == "state"]
        pred_v = [v for v in violations if v["layer"] == "prediction"]
        assert len(state_v) == 3  # identity + refund(unresolved) + refund(not_in_known)
        assert len(pred_v) == 1  # cancel success without cancelled delta


# ============================================================================
# Consistency loss tests
# ============================================================================

class TestComputeConsistencyLoss:
    def test_zero_loss_no_violations(self):
        result = compute_consistency_loss(
            business_state={"order_status": "pending"},
            belief_state={"missing_slots": [], "known_slots": {}, "intent": "cancel_order"},
            prediction={
                "tool_success": True,
                "business_delta": {"order_status": "cancelled"},
            },
        )
        assert result["total_violations"] == 0
        assert result["loss"] == 0.0
        assert result["differentiable"] is False

    def test_state_violations_only(self):
        result = compute_consistency_loss(
            business_state={"identity_verified": True, "refund_status": "issued"},
            belief_state={
                "missing_slots": ["identity_verification"],
                "unresolved_issues": ["refund pending"],
                "known_slots": {},
            },
            prediction=None,
        )
        assert result["state_violations"] == 3  # identity + refund(unresolved) + refund(not_in_known)
        assert result["prediction_violations"] == 0
        assert result["loss"] == 3.0

    def test_prediction_violations_only(self):
        result = compute_consistency_loss(
            business_state={},
            belief_state={"missing_slots": [], "known_slots": {}},
            prediction={
                "tool_success": False,
                "business_delta": {"order_status": "cancelled"},
                "candidate_action": {"tool_call": {"name": "cancel_order", "arguments": {}}},
            },
        )
        assert result["prediction_violations"] >= 1
        assert result["loss"] >= 1.0

    def test_structured_output_fields(self):
        result = compute_consistency_loss(
            business_state={"identity_verified": True},
            belief_state={"missing_slots": ["identity_verification"]},
            prediction={},
        )
        assert "state_violation_ids" in result
        assert "prediction_violation_ids" in result
        assert "total_violations" in result
        assert "loss" in result
        assert "differentiable" in result
        assert "state_identity_verified_vs_missing_slot" in result["state_violation_ids"]
