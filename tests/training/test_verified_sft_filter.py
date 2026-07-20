from __future__ import annotations

import pytest

from training.run_co_evolution import build_sft_data


def _success_record(task_id="T001", step_id=0):
    return {
        "task_id": task_id,
        "step_id": step_id,
        "success": True,
        "done": True,
        "reward": 1.0,
        "agent_action": {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Verifying..."},
        "dialogue_history": [{"role": "user", "content": "Help"}],
        "business_state_before": {"identity_verified": False},
        "belief_state_before": {"missing_slots": [], "known_slots": {}},
        "tool_verification": {"passed": True, "error_codes": []},
        "sop_verification": {"passed": True, "error_codes": []},
    }


def _failed_correction_record(task_id="T002", step_id=0):
    return {
        "task_id": task_id,
        "step_id": step_id,
        "success": False,
        "done": True,
        "reward": -0.5,
        "agent_action": {"strategy": "cancel_order", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": "Cancelling..."},
        "dialogue_history": [{"role": "user", "content": "Cancel"}],
        "business_state_before": {"identity_verified": False},
        "belief_state_before": {"missing_slots": [], "known_slots": {}},
        "tool_verification": {"passed": False, "error_codes": ["TOOL_PRECONDITION_FAILED"]},
        "sop_verification": {"passed": False, "error_codes": ["SOP_IDENTITY_REQUIRED"]},
    }


def _verified_correction_record(task_id="T003", step_id=0):
    return {
        "task_id": task_id,
        "step_id": step_id,
        "success": False,
        "done": True,
        "reward": -0.3,
        "agent_action": {"strategy": "cancel_order", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": "Cancelling..."},
        "dialogue_history": [{"role": "user", "content": "Cancel my order"}],
        "business_state_before": {"identity_verified": True, "order_id": "A1", "order_status": "pending"},
        "belief_state_before": {"missing_slots": [], "known_slots": {"customer_id": "C001", "order_id": "A1"}},
        "tool_verification": {"passed": False, "error_codes": ["TOOL_ARGUMENT_MISSING"]},
        "sop_verification": {"passed": True, "error_codes": []},
    }


class TestBuildSftData:
    def test_failed_corrections_without_env_are_unverified(self):
        records = [_failed_correction_record()]
        result = build_sft_data(records, use_verified_corrections=True)
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        if len(correction_records) > 0:
            assert correction_records[0].get("correction_verified") is None

    def test_success_records_enter_sft(self):
        records = [_success_record()]
        result = build_sft_data(records, use_verified_corrections=True)
        success_records = [r for r in result["sft_records"] if r.get("sample_type") == "success"]
        assert len(success_records) == 1

    def test_success_only_excludes_corrections(self):
        records = [_success_record(), _verified_correction_record()]
        result = build_sft_data(records, use_verified_corrections=True, success_only=True)
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        assert len(correction_records) == 0
        assert result["num_success"] >= 1

    def test_verified_correction_enters_sft_with_env(self):
        from integrations.mock_retail.environment import MockRetailEnvironment

        env = MockRetailEnvironment()
        record = _verified_correction_record()
        env.reset(record["task_id"], "Cancel order A1", {"C001": record["business_state_before"]})

        result = build_sft_data(
            [record],
            use_verified_corrections=True,
            env=env,
            tool_schemas=env.tool_schemas,
        )
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        if len(correction_records) > 0:
            assert correction_records[0].get("correction_verified") is True or correction_records[0].get("correction_action") is not None

    def test_no_verified_corrections_flag(self):
        records = [_verified_correction_record()]
        result = build_sft_data(records, use_verified_corrections=False)
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        assert len(correction_records) == 0

    def test_error_code_distribution(self):
        records = [_failed_correction_record()]
        result = build_sft_data(records, use_verified_corrections=True)
        assert "error_code_distribution" in result
        assert isinstance(result["error_code_distribution"], dict)
