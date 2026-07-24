from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from customer_service.policy_metrics import (
    compute_policy_metrics,
    compute_cost_metrics,
    aggregate_round_metrics,
)
from training.aggregate_metrics import collect_experiment_results, format_summary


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
    goal="query",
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
        "goal": goal,
    }
    if outcome_verification is not None:
        rec["outcome_verification"] = outcome_verification
    return rec


class TestComputePolicyMetrics:
    def test_empty_records(self):
        result = compute_policy_metrics([])
        assert result["json_valid_rate"] == 0.0
        assert result["num_episodes"] == 0

    def test_single_success_episode(self):
        records = [
            _make_record(task_id="T1", episode_id="T1", step_id=0, parse_success=True, tool_call={"name": "verify_customer", "arguments": {"customer_id": "C1"}}, tool_verification={"passed": True, "error_codes": [], "details": []}, success=True, done=True, outcome_verification={"task_success": True, "goal_progress": 1.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []}),
        ]
        result = compute_policy_metrics(records)
        assert result["json_valid_rate"] == 1.0
        assert result["task_success_rate"] == 1.0
        assert result["goal_progress_avg"] == 1.0
        assert result["num_episodes"] == 1
        assert result["tool_schema_valid_rate"] == 1.0

    def test_invalid_tool_call(self):
        records = [
            _make_record(tool_call={"name": "cancel_order", "arguments": {"order_id": "A1"}}, tool_verification={"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []}, sop_verification={"passed": False, "error_codes": ["SOP_VIOLATION"], "details": []}),
        ]
        result = compute_policy_metrics(records)
        assert result["invalid_tool_call_rate"] == 1.0
        assert result["sop_violation_rate"] == 1.0
        assert result["tool_schema_valid_rate"] == 0.0

    def test_json_parse_failure(self):
        records = [
            _make_record(parse_success=False),
        ]
        result = compute_policy_metrics(records)
        assert result["json_valid_rate"] == 0.0

    def test_no_tool_call(self):
        records = [
            _make_record(tool_call=None),
        ]
        result = compute_policy_metrics(records)
        assert result["invalid_tool_call_rate"] == 0.0
        assert result["tool_schema_valid_rate"] == 0.0

    def test_multiple_episodes(self):
        records = [
            _make_record(task_id="T1", episode_id="T1", success=True, done=True, outcome_verification={"task_success": True, "goal_progress": 1.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []}),
            _make_record(task_id="T2", episode_id="T2", success=False, done=True, outcome_verification={"task_success": False, "goal_progress": 0.5, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []}),
        ]
        result = compute_policy_metrics(records)
        assert result["num_episodes"] == 2
        assert result["task_success_rate"] == 0.5
        assert result["goal_progress_avg"] == 0.75

    def test_multi_step_episode(self):
        records = [
            _make_record(task_id="T1", episode_id="T1", step_id=0, done=False),
            _make_record(task_id="T1", episode_id="T1", step_id=1, done=False),
            _make_record(task_id="T1", episode_id="T1", step_id=2, success=True, done=True, outcome_verification={"task_success": True, "goal_progress": 1.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []}),
        ]
        result = compute_policy_metrics(records)
        assert result["num_episodes"] == 1
        assert result["avg_steps"] == 3.0

    def test_unnecessary_tool_calls(self):
        records = [
            _make_record(task_id="T1", episode_id="T1", tool_call={"name": "cancel_order", "arguments": {"order_id": "A1"}}, tool_verification={"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []}),
        ]
        result = compute_policy_metrics(records)
        assert result["unnecessary_tool_calls_avg"] == 1.0


class TestComputeCostMetrics:
    def test_basic_cost(self):
        result = compute_cost_metrics(
            num_trajectories=20,
            wm_training_seconds=3600,
            policy_training_seconds=1800,
            correction_candidates=10,
            correction_verified=7,
        )
        assert result["wm_training_hours"] == 1.0
        assert result["policy_training_hours"] == 0.5
        assert result["correction_replay_pass_rate"] == 0.7

    def test_zero_candidates(self):
        result = compute_cost_metrics(correction_candidates=0, correction_verified=0)
        assert result["correction_replay_pass_rate"] == 0.0


class TestAggregateRoundMetrics:
    def test_empty(self):
        result = aggregate_round_metrics([])
        assert result["num_rounds"] == 0

    def test_single_round(self):
        rounds = [{"round_id": 0, "policy_metrics": {"task_success_rate": 0.5, "goal_progress_avg": 0.5, "json_valid_rate": 0.8, "tool_schema_valid_rate": 0.9}}]
        result = aggregate_round_metrics(rounds)
        assert result["improvement"]["task_success_rate"]["delta"] == 0.0
        assert result["wm_forgetting"] is None

    def test_improvement_across_rounds(self):
        rounds = [
            {"round_id": 0, "policy_metrics": {"task_success_rate": 0.2, "goal_progress_avg": 0.3, "json_valid_rate": 0.6, "tool_schema_valid_rate": 0.7}},
            {"round_id": 1, "policy_metrics": {"task_success_rate": 0.6, "goal_progress_avg": 0.7, "json_valid_rate": 0.9, "tool_schema_valid_rate": 0.95}},
        ]
        result = aggregate_round_metrics(rounds)
        assert result["improvement"]["task_success_rate"]["delta"] == pytest.approx(0.4)
        assert result["improvement"]["json_valid_rate"]["delta"] == pytest.approx(0.3)

    def test_wm_forgetting(self):
        rounds = [
            {"round_id": 0, "policy_metrics": {}, "wm_metrics": {"business_delta_metrics": {"business_delta_exact_match": 0.8}}},
            {"round_id": 1, "policy_metrics": {}, "wm_metrics": {"business_delta_metrics": {"business_delta_exact_match": 0.6}}},
        ]
        result = aggregate_round_metrics(rounds)
        assert result["wm_forgetting"] == pytest.approx(0.2)


class TestAggregateMetricsScript:
    def test_collect_from_summary(self, tmp_path):
        summary = {
            "base_metrics": {"task_success_rate": 0.2},
            "rounds": [{"round_id": 0, "policy_metrics": {"task_success_rate": 0.5}}],
            "num_rounds_completed": 1,
        }
        (tmp_path / "summary.json").write_text(json.dumps(summary))
        result = collect_experiment_results(str(tmp_path))
        assert result["base_metrics"]["task_success_rate"] == 0.2

    def test_collect_from_round_dirs(self, tmp_path):
        base_metrics = {"task_success_rate": 0.2, "num_episodes": 5}
        (tmp_path / "base_metrics.json").write_text(json.dumps(base_metrics))

        round_dir = tmp_path / "round_0"
        round_dir.mkdir()
        rm = {"round_id": 0, "policy_metrics": {"task_success_rate": 0.4}}
        (round_dir / "round_metrics.json").write_text(json.dumps(rm))

        result = collect_experiment_results(str(tmp_path))
        assert result["num_rounds_completed"] == 1

    def test_format_summary(self):
        data = {
            "base_metrics": {"task_success_rate": 0.2, "json_valid_rate": 0.7, "tool_schema_valid_rate": 0.8, "avg_steps": 8.0},
            "rounds": [
                {"round_id": 0, "policy_metrics": {"task_success_rate": 0.5, "json_valid_rate": 0.9, "tool_schema_valid_rate": 0.95, "invalid_tool_call_rate": 0.05, "sop_violation_rate": 0.02, "goal_progress_avg": 0.6, "avg_steps": 7.0}, "sft_data_stats": {"total": 20}, "cost_metrics": {"wm_training_hours": 0.5, "policy_training_hours": 0.25, "correction_replay_pass_rate": 0.7}},
            ],
        }
        report = format_summary(data)
        assert "Base Metrics" in report
        assert "Round 0" in report
        assert "0.5" in report

    def test_missing_dir_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            collect_experiment_results(str(tmp_path / "nonexistent"))


class TestBackwardCompatibility:
    def test_policy_metrics_has_success_rate_field(self):
        records = [_make_record(success=True, done=True, outcome_verification={"task_success": True, "goal_progress": 1.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []})]
        result = compute_policy_metrics(records)
        assert "success_count" in result
        assert "num_episodes" in result
        assert "task_success_rate" in result
        assert result["success_count"] == 1
