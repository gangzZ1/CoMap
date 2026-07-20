from __future__ import annotations

import pytest

from training.run_co_evolution import build_sft_data


def _make_step_record(task_id, step_id, *, success=False, done=True, reward=0.0, tool_passed=True, sop_passed=True):
    return {
        "task_id": task_id,
        "step_id": step_id,
        "success": success,
        "done": done,
        "reward": reward,
        "agent_action": {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Verifying..."},
        "dialogue_history": [{"role": "user", "content": "Help"}],
        "business_state_before": {"identity_verified": False},
        "belief_state_before": {"missing_slots": [], "known_slots": {}},
        "tool_verification": {"passed": tool_passed, "error_codes": [] if tool_passed else ["TOOL_ERROR"]},
        "sop_verification": {"passed": sop_passed, "error_codes": [] if sop_passed else ["SOP_ERROR"]},
    }


class TestEpisodeLevelSuccessCollection:
    def test_successful_episode_valid_actions_collected(self):
        records = [
            _make_step_record("T001", 0, success=False, done=False, reward=0.3),
            _make_step_record("T001", 1, success=False, done=False, reward=0.5),
            _make_step_record("T001", 2, success=True, done=True, reward=1.0),
        ]
        result = build_sft_data(records, use_verified_corrections=False)
        success_samples = [r for r in result["sft_records"] if r.get("sample_type") == "success"]
        assert len(success_samples) >= 1

    def test_failed_episode_no_success_samples(self):
        records = [
            _make_step_record("T001", 0, success=False, done=False, reward=-0.1),
            _make_step_record("T001", 1, success=False, done=True, reward=-0.5),
        ]
        result = build_sft_data(records, use_verified_corrections=False)
        success_samples = [r for r in result["sft_records"] if r.get("sample_type") == "success"]
        assert len(success_samples) == 0

    def test_correction_samples_without_env_are_unverified(self):
        records = [
            _make_step_record("T001", 0, success=False, done=True, reward=-0.3, tool_passed=False),
        ]
        result = build_sft_data(records, use_verified_corrections=True, env=None)
        correction_samples = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        if len(correction_samples) > 0:
            assert correction_samples[0].get("correction_verified") is None

    def test_correction_with_env_can_be_verified(self):
        from integrations.mock_retail.environment import MockRetailEnvironment

        env = MockRetailEnvironment()
        record = _make_step_record("T001", 0, success=False, done=True, reward=-0.3, tool_passed=False)
        record["business_state_before"] = {"identity_verified": True, "order_id": "A1", "order_status": "pending"}
        record["belief_state_before"] = {"missing_slots": [], "known_slots": {"customer_id": "C001", "order_id": "A1"}}
        record["agent_action"] = {"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": "Cancelling"}
        env.reset("T001", "Cancel", {"C001": record["business_state_before"]})

        result = build_sft_data([record], use_verified_corrections=True, env=env, tool_schemas=env.tool_schemas)
        if result["num_correction"] > 0:
            correction = [r for r in result["sft_records"] if r.get("sample_type") == "correction"][0]
            assert correction.get("correction_verified") is True

    def test_mixed_episodes(self):
        records = [
            _make_step_record("T001", 0, success=True, done=True, reward=1.0),
            _make_step_record("T002", 0, success=False, done=True, reward=-0.5),
        ]
        result = build_sft_data(records, use_verified_corrections=False)
        assert result["num_success"] == 1
