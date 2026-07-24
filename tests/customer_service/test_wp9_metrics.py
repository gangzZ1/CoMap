from __future__ import annotations

import pytest

from customer_service.policy_metrics import (
    compute_effect_metrics,
    compute_wm_metrics,
    compute_cost_metrics,
    compute_gate_metrics,
    compute_replay_metrics,
    compute_wm_calibration_metrics,
)


def _make_record(
    *,
    task_id="T1",
    episode_id="T1",
    step_id=0,
    success=False,
    done=True,
    parse_success=True,
    tool_call=None,
    tool_verification=None,
    sop_verification=None,
    outcome_verification=None,
    reward=0.0,
    wm_prediction=None,
    business_risk=0.0,
    tool_result=None,
):
    action = {"strategy": "help", "tool_call": tool_call, "response": "ok"}
    rec = {
        "task_id": task_id,
        "episode_id": episode_id,
        "step_id": step_id,
        "agent_action": action,
        "parse_success": parse_success,
        "tool_verification": tool_verification or {"passed": True, "error_codes": [], "details": []},
        "sop_verification": sop_verification or {"passed": True, "error_codes": [], "details": []},
        "success": success,
        "done": done,
        "reward": reward,
        "business_risk": business_risk,
    }
    if outcome_verification is not None:
        rec["outcome_verification"] = outcome_verification
    if wm_prediction is not None:
        rec["wm_prediction"] = wm_prediction
    if tool_result is not None:
        rec["tool_result"] = tool_result
    return rec


class TestComputeEffectMetrics:
    def test_empty_records(self):
        result = compute_effect_metrics([])
        assert result["task_success_rate"] == 0.0
        assert result["num_episodes"] == 0

    def test_single_success(self):
        records = [
            _make_record(
                task_id="T1",
                success=True,
                done=True,
                tool_call={"name": "verify_customer", "arguments": {"customer_id": "C1"}},
                tool_verification={"passed": True, "error_codes": [], "details": []},
                outcome_verification={"task_success": True, "goal_progress": 1.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []},
                tool_result={"success": True},
            ),
        ]
        result = compute_effect_metrics(records)
        assert result["task_success_rate"] == 1.0
        assert result["tool_schema_valid_rate"] == 1.0
        assert result["tool_execution_success_rate"] == 1.0
        assert result["goal_progress_avg"] == 1.0
        assert result["avg_turns"] == 1.0
        assert result["irreversible_side_effect_rate"] == 0.0

    def test_with_val_records(self):
        train_records = [_make_record(task_id="T1", success=True, outcome_verification={"task_success": True, "goal_progress": 0.5, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []})]
        val_records = [_make_record(task_id="V1", success=False, outcome_verification={"task_success": False, "goal_progress": 0.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []})]
        result = compute_effect_metrics(train_records, val_records=val_records)
        assert result["task_success_rate"] == 0.0
        assert result["num_episodes"] == 1

    def test_invalid_tool_and_sop(self):
        records = [
            _make_record(
                tool_call={"name": "cancel_order", "arguments": {}},
                tool_verification={"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []},
                sop_verification={"passed": False, "error_codes": ["SOP_VIOLATION"], "details": []},
            ),
        ]
        result = compute_effect_metrics(records)
        assert result["invalid_tool_call_rate"] == 1.0
        assert result["sop_violation_rate"] == 1.0
        assert result["tool_schema_valid_rate"] == 0.0

    def test_irreversible_side_effect(self):
        records = [
            _make_record(
                task_id="T1",
                success=False,
                outcome_verification={"task_success": False, "goal_progress": 0.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": ["order_status changed"]},
            ),
        ]
        result = compute_effect_metrics(records)
        assert result["irreversible_side_effect_rate"] == 1.0


class TestComputeWmMetrics:
    def test_empty_records(self):
        result = compute_wm_metrics({}, [])
        assert result["tool_success_accuracy"] == 0.0
        assert result["num_val_records"] == 0

    def test_with_wm_eval_result(self):
        wm_eval_result = {
            "metrics": {
                "tool_success_metrics": {"tool_success_accuracy": 0.8, "tool_success_precision": 0.75, "tool_success_recall": 0.85, "num_samples": 10},
                "business_delta_metrics": {"business_delta_exact_match": 0.6, "business_field_macro_f1": 0.7},
                "belief_metrics": {"belief_field_macro_f1": 0.65},
                "next_user_act_metrics": {"next_user_act_accuracy": 0.9},
            }
        }
        records = [_make_record(wm_prediction={"goal_progress": 0.5, "terminal_success_probability": 0.6, "business_risk": 0.2}, business_risk=0.0)]
        result = compute_wm_metrics(wm_eval_result, records)
        assert result["tool_success_accuracy"] == 0.8
        assert result["business_delta_exact_match"] == 0.6
        assert result["next_user_act_accuracy"] == 0.9
        assert result["wm_prediction_coverage"] == 1.0

    def test_business_risk_auroc(self):
        records = []
        for i in range(10):
            records.append(_make_record(
                wm_prediction={"business_risk": 0.9 - i * 0.1, "goal_progress": 0.5, "terminal_success_probability": 0.5},
                business_risk=1.0 if i < 5 else 0.0,
            ))
        result = compute_wm_metrics({}, records)
        assert result["business_risk_auroc"] > 0.0

    def test_no_wm_predictions(self):
        records = [_make_record()]
        result = compute_wm_metrics({}, records)
        assert result["wm_prediction_coverage"] == 0.0
        assert result["business_risk_auroc"] == 0.0


class TestComputeCostMetricsEnhanced:
    def test_new_fields(self):
        result = compute_cost_metrics(
            num_trajectories=10,
            policy_call_count=100,
            wm_call_count=50,
            avg_candidate_count=3.5,
            avg_replay_count=1.2,
            replay_additional_latency_seconds=5.0,
            total_inference_tokens=50000,
            successful_tasks=8,
        )
        assert result["policy_calls_per_task"] == pytest.approx(10.0)
        assert result["wm_calls_per_task"] == pytest.approx(5.0)
        assert result["avg_candidate_count"] == 3.5
        assert result["avg_replay_count"] == 1.2
        assert result["replay_additional_latency_seconds"] == 5.0
        assert result["cost_per_successful_task_seconds"] == pytest.approx(0.0)

    def test_backward_compatible(self):
        result = compute_cost_metrics(num_trajectories=5, wm_training_seconds=3600)
        assert result["wm_training_hours"] == 1.0
        assert result["policy_calls_per_task"] == 0.0


class TestComputeGateMetrics:
    def test_empty(self):
        result = compute_gate_metrics([])
        assert result["avg_disagreement"] == 0.0
        assert result["high_confidence_error_rate"] == 0.0
        assert result["auroc_disagreement_vs_error"] == 0.0

    def test_basic(self):
        gate_records = [
            {"total_disagreement": 0.1, "gate_decision": "accept_prediction", "wm_error": False},
            {"total_disagreement": 0.4, "gate_decision": "require_replay", "wm_error": True},
            {"total_disagreement": 0.8, "gate_decision": "reject_or_regenerate", "wm_error": True},
        ]
        result = compute_gate_metrics(gate_records)
        assert result["num_accept"] == 1
        assert result["num_replay"] == 1
        assert result["num_reject"] == 1
        assert result["replay_trigger_rate"] == pytest.approx(1 / 3)
        assert result["high_confidence_error_rate"] == 0.0

    def test_high_confidence_error(self):
        gate_records = [
            {"total_disagreement": 0.05, "gate_decision": "accept_prediction", "wm_error": True},
            {"total_disagreement": 0.1, "gate_decision": "accept_prediction", "wm_error": False},
        ]
        result = compute_gate_metrics(gate_records)
        assert result["high_confidence_error_rate"] == 0.5

    def test_auroc(self):
        gate_records = [
            {"total_disagreement": 0.9, "gate_decision": "reject", "wm_error": True},
            {"total_disagreement": 0.1, "gate_decision": "accept_prediction", "wm_error": False},
            {"total_disagreement": 0.8, "gate_decision": "reject", "wm_error": True},
            {"total_disagreement": 0.2, "gate_decision": "accept_prediction", "wm_error": False},
        ]
        result = compute_gate_metrics(gate_records)
        assert result["auroc_disagreement_vs_error"] == 1.0


class TestComputeReplayMetrics:
    def test_empty(self):
        result = compute_replay_metrics([])
        assert result["replay_pass_rate"] == 0.0
        assert result["side_effect_rejection_rate"] == 0.0

    def test_basic(self):
        replay_results = [
            {"correction_valid": True, "strictly_better": True, "progress_gain": 0.3, "reward_gain": 0.5, "rejection_reasons": []},
            {"correction_valid": False, "strictly_better": False, "progress_gain": 0.0, "reward_gain": -0.1, "rejection_reasons": ["new_severe_side_effects: order_status"]},
        ]
        result = compute_replay_metrics(replay_results)
        assert result["replay_pass_rate"] == pytest.approx(0.5)
        assert result["strict_improvement_rate"] == pytest.approx(0.5)
        assert result["side_effect_rejection_rate"] == pytest.approx(0.5)
        assert result["avg_progress_gain"] == pytest.approx(0.15)
        assert result["avg_reward_gain"] == pytest.approx(0.2)


class TestComputeWmCalibrationMetrics:
    def test_empty(self):
        result = compute_wm_calibration_metrics([])
        assert result["goal_progress_mae"] == 0.0
        assert result["terminal_success_brier_score"] == 0.0

    def test_calibration(self):
        records = [
            _make_record(
                wm_prediction={"goal_progress": 0.8, "terminal_success_probability": 0.9},
                outcome_verification={"goal_progress": 1.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []},
                success=True,
            ),
            _make_record(
                wm_prediction={"goal_progress": 0.3, "terminal_success_probability": 0.2},
                outcome_verification={"goal_progress": 0.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []},
                success=False,
            ),
        ]
        result = compute_wm_calibration_metrics(records)
        assert result["goal_progress_mae"] == pytest.approx(0.25)
        assert result["terminal_success_brier_score"] > 0.0
