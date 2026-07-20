from __future__ import annotations

import pytest

from world_model.structured_metrics import (
    compute_json_valid_rate,
    compute_tool_success_metrics,
    compute_business_delta_metrics,
    compute_belief_metrics,
    compute_next_user_act_accuracy,
    compute_all_world_model_metrics,
)


class TestComputeJsonValidRate:
    def test_all_valid(self):
        results = [{"parse_success": True}, {"parse_success": True}]
        out = compute_json_valid_rate(results)
        assert out["json_valid_rate"] == 1.0
        assert out["num_valid"] == 2

    def test_half_valid(self):
        results = [{"parse_success": True}, {"parse_success": False}]
        out = compute_json_valid_rate(results)
        assert out["json_valid_rate"] == 0.5

    def test_empty(self):
        out = compute_json_valid_rate([])
        assert out["json_valid_rate"] == 0.0
        assert out["num_total"] == 0

    def test_missing_key_defaults_false(self):
        results = [{}]
        out = compute_json_valid_rate(results)
        assert out["num_valid"] == 0


class TestComputeToolSuccessMetrics:
    def test_all_correct(self):
        results = [
            {"prediction": {"tool_success": True}, "true_tool_success": True},
            {"prediction": {"tool_success": False}, "true_tool_success": False},
        ]
        out = compute_tool_success_metrics(results)
        assert out["tool_success_accuracy"] == 1.0
        assert out["tool_success_f1"] == 1.0

    def test_no_prediction_skipped(self):
        results = [{"prediction": None, "true_tool_success": True}]
        out = compute_tool_success_metrics(results)
        assert out["num_samples"] == 0

    def test_partial(self):
        results = [
            {"prediction": {"tool_success": True}, "true_tool_success": True},
            {"prediction": {"tool_success": True}, "true_tool_success": False},
            {"prediction": {"tool_success": False}, "true_tool_success": True},
        ]
        out = compute_tool_success_metrics(results)
        assert out["tool_success_accuracy"] == pytest.approx(1 / 3, abs=1e-6)
        assert out["num_samples"] == 3


class TestComputeBusinessDeltaMetrics:
    def test_exact_match(self):
        results = [
            {"prediction": {"business_delta": {"order_status": "cancelled"}}, "true_business_delta": {"order_status": "cancelled"}},
        ]
        out = compute_business_delta_metrics(results)
        assert out["business_delta_exact_match"] == 1.0
        assert out["business_field_macro_f1"] == 1.0

    def test_partial_match(self):
        results = [
            {
                "prediction": {"business_delta": {"order_status": "cancelled", "payment_status": "paid"}},
                "true_business_delta": {"order_status": "cancelled", "refund_status": "issued"},
            },
        ]
        out = compute_business_delta_metrics(results)
        assert out["business_delta_exact_match"] == 0.0
        assert out["business_field_macro_f1"] == pytest.approx(1 / 3, abs=1e-6)

    def test_no_prediction(self):
        results = [{"prediction": None, "true_business_delta": {}}]
        out = compute_business_delta_metrics(results)
        assert out["num_samples"] == 0


class TestComputeBeliefMetrics:
    def test_exact_match(self):
        results = [
            {
                "prediction": {"belief_transition": {"intent": "cancel_order", "missing_slots": []}},
                "true_belief_transition": {"intent": "cancel_order", "missing_slots": []},
            },
        ]
        out = compute_belief_metrics(results)
        assert out["belief_field_macro_f1"] == 1.0

    def test_list_order_independent(self):
        results = [
            {
                "prediction": {"belief_transition": {"missing_slots": ["a", "b"]}},
                "true_belief_transition": {"missing_slots": ["b", "a"]},
            },
        ]
        out = compute_belief_metrics(results)
        assert out["belief_field_macro_f1"] == 1.0

    def test_no_prediction(self):
        results = [{"prediction": None, "true_belief_transition": {}}]
        out = compute_belief_metrics(results)
        assert out["num_samples"] == 0


class TestComputeNextUserActAccuracy:
    def test_all_correct(self):
        results = [
            {"prediction": {"next_user_act": "provide_info"}, "true_next_user_act": "provide_info"},
            {"prediction": {"next_user_act": "confirm"}, "true_next_user_act": "confirm"},
        ]
        out = compute_next_user_act_accuracy(results)
        assert out["next_user_act_accuracy"] == 1.0

    def test_half_correct(self):
        results = [
            {"prediction": {"next_user_act": "provide_info"}, "true_next_user_act": "provide_info"},
            {"prediction": {"next_user_act": "confirm"}, "true_next_user_act": "deny"},
        ]
        out = compute_next_user_act_accuracy(results)
        assert out["next_user_act_accuracy"] == 0.5

    def test_no_prediction(self):
        results = [{"prediction": None, "true_next_user_act": "provide_info"}]
        out = compute_next_user_act_accuracy(results)
        assert out["num_samples"] == 0


class TestComputeAllWorldModelMetrics:
    def test_returns_all_sections(self):
        results = [
            {
                "prediction": {"tool_success": True, "business_delta": {}, "belief_transition": {}, "next_user_act": "confirm"},
                "parse_success": True,
                "true_tool_success": True,
                "true_business_delta": {},
                "true_belief_transition": {},
                "true_next_user_act": "confirm",
            },
        ]
        out = compute_all_world_model_metrics(results)
        assert "json_valid_rate_metrics" in out
        assert "tool_success_metrics" in out
        assert "business_delta_metrics" in out
        assert "belief_metrics" in out
        assert "next_user_act_metrics" in out
