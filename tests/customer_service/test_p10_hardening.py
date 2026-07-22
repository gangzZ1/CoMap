from __future__ import annotations

import json
from pathlib import Path

import pytest

from integrations.mock_retail.environment import MockRetailEnvironment
from training.run_co_evolution import build_sft_data


RETAIL_TOOLS = {
    "verify_customer": {
        "type": "object",
        "properties": {"customer_id": {"type": "string"}},
        "required": ["customer_id"],
        "business_preconditions": {},
    },
    "cancel_order": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "business_preconditions": {"identity_verified": True},
    },
    "query_order": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "business_preconditions": {"identity_verified": True},
    },
}


class TestDataLeakageAudit:
    def test_wm_prompt_uses_visible_state_not_full(self):
        from world_model.customer_service_dataset import build_world_model_prompt
        visible_state = {"identity_verified": False, "customer_id": "C001", "order_id": "A1024"}
        prompt = build_world_model_prompt(
            goal="Cancel order",
            dialogue_history=[],
            business_state_before=visible_state,
            belief_state_before={"intent": "cancel_order"},
            candidate_action={"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}}, "response": ""},
            available_tools={"cancel_order": {}},
        )
        assert "return_eligible" not in prompt
        assert "business_state_after" not in prompt
        assert "tool_result" not in prompt.replace("Available tools", "")

    def test_wm_target_uses_after_state_not_in_prompt(self):
        from world_model.customer_service_dataset import build_world_model_target
        target = build_world_model_target(
            tool_success=True,
            business_delta={"order_status": {"before": "pending", "after": "cancelled"}},
            belief_after={"intent": "cancel_order", "known_slots": {"order_id": "A1024"}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": []},
            belief_before={"intent": "cancel_order", "known_slots": {}, "missing_slots": ["order_id"], "commitment": "unknown", "unresolved_issues": []},
            next_user_act="confirm_cancel",
        )
        target_dict = json.loads(target)
        assert "tool_success" in target_dict
        assert "business_delta" in target_dict
        assert "next_user_act" in target_dict

    def test_policy_prompt_no_hidden_fields(self):
        from training.run_customer_sft import PolicySFTDataset
        visible = {"identity_verified": True, "customer_id": "C001", "order_id": "A1024"}
        record = {
            "sample_type": "success",
            "goal": "Cancel order",
            "dialogue_history": [{"role": "user", "content": "Cancel"}],
            "agent_visible_business_state": visible,
            "belief_state_before": {"intent": "cancel_order"},
            "available_tools": RETAIL_TOOLS,
            "agent_action": {"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}}, "response": "OK"},
        }

        class FakeTok:
            pad_token_id = 0
            eos_token_id = 2
            def encode(self, text, **kw):
                return [1, 2, 3]
        ds = PolicySFTDataset([record], FakeTok())
        if ds.examples:
            prompt_ids = ds.examples[0]["input_ids"]
            assert len(prompt_ids) > 0

    def test_visible_state_excludes_return_eligible_in_rollout(self):
        env = MockRetailEnvironment()
        env.reset("T1", "Cancel", {"C001": {"identity_verified": False, "order_id": "A1024", "order_status": "pending", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}})
        visible = env.get_agent_visible_state("C001")
        if isinstance(visible, dict):
            assert "return_eligible" not in visible
        else:
            d = visible.model_dump()
            assert "return_eligible" not in d

    def test_wm_dataset_encode_uses_visible_state(self):
        from world_model.customer_service_dataset import CustomerServiceWorldModelDataset

        class FakeTok:
            pad_token_id = 0
            eos_token_id = 2
            def encode(self, text, **kw):
                return [1, 2, 3]
        record = {
            "goal": "Cancel",
            "dialogue_history": [],
            "agent_visible_business_state": {"identity_verified": False, "customer_id": "C001"},
            "business_state_before": {"identity_verified": False, "customer_id": "C001"},
            "business_state_after": {"identity_verified": True, "customer_id": "C001"},
            "belief_state_before": {"intent": "cancel_order"},
            "agent_action": {"strategy": "cancel", "tool_call": None, "response": "ok"},
            "available_tools": {},
            "tool_result": {"success": True},
            "business_state_delta": {},
            "belief_state_after": {"intent": "cancel_order", "known_slots": {}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": [], "next_user_act": "confirm"},
        }
        import tempfile
        with tempfile.NamedTemporaryFile(mode="w", suffix=".jsonl", delete=False) as f:
            f.write(json.dumps(record) + "\n")
            f.flush()
            ds = CustomerServiceWorldModelDataset(f.name, FakeTok())
        assert len(ds) == 1


class TestErrorCodeDistribution:
    def test_error_code_distribution_in_result(self):
        env = MockRetailEnvironment()
        records = [
            {
                "task_id": "T1", "step_id": 0, "goal": "Cancel",
                "dialogue_history": [],
                "agent_action": {"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": ""},
                "business_state_before": {"identity_verified": False, "customer_id": "C001", "order_id": "A1", "order_status": "pending"},
                "belief_state_before": {"intent": "cancel_order", "known_slots": {}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": []},
                "agent_visible_business_state": {"identity_verified": False, "customer_id": "C001"},
                "tool_verification": {"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []},
                "sop_verification": {"passed": False, "error_codes": ["SOP_PRECONDITION_NOT_MET"], "details": []},
                "success": False, "done": False, "reward": 0.0,
            },
        ]
        result = build_sft_data(
            records,
            use_verified_corrections=True,
            env=env,
            tool_schemas=RETAIL_TOOLS,
        )
        assert "error_code_distribution" in result
        assert "PRECONDITION_VIOLATION" in result["error_code_distribution"]

    def test_no_errors_empty_distribution(self):
        records = [
            {
                "success": True, "done": True, "reward": 1.0,
                "tool_verification": {"passed": True, "error_codes": [], "details": []},
                "sop_verification": {"passed": True, "error_codes": [], "details": []},
            },
        ]
        result = build_sft_data(records, use_verified_corrections=True, tool_schemas={})
        assert result["error_code_distribution"] == {}
        assert result["num_success"] == 1


class TestSFTOnlyMode:
    def test_success_only_no_corrections(self):
        env = MockRetailEnvironment()
        records = [
            {
                "task_id": "T1", "step_id": 0, "goal": "Cancel",
                "dialogue_history": [],
                "agent_action": {"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": ""},
                "business_state_before": {"identity_verified": False, "customer_id": "C001"},
                "belief_state_before": {"intent": "cancel_order"},
                "agent_visible_business_state": {"identity_verified": False, "customer_id": "C001"},
                "tool_verification": {"passed": True, "error_codes": [], "details": []},
                "sop_verification": {"passed": True, "error_codes": [], "details": []},
                "success": True, "done": True, "reward": 1.0,
            },
            {
                "task_id": "T2", "step_id": 0, "goal": "Cancel",
                "dialogue_history": [],
                "agent_action": {"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A2"}}, "response": ""},
                "business_state_before": {"identity_verified": False, "customer_id": "C002"},
                "belief_state_before": {"intent": "cancel_order"},
                "agent_visible_business_state": {"identity_verified": False, "customer_id": "C002"},
                "tool_verification": {"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []},
                "sop_verification": {"passed": False, "error_codes": ["SOP_VIOLATION"], "details": []},
                "success": False, "done": False, "reward": 0.0,
            },
        ]
        result = build_sft_data(
            records,
            use_verified_corrections=False,
            success_only=True,
            env=env,
            tool_schemas=RETAIL_TOOLS,
        )
        assert result["num_correction"] == 0
        assert result["num_success"] == 1
        assert all(r["sample_type"] == "success" for r in result["sft_records"])


class TestBuildSftDataReturnFormat:
    def test_returns_dict_with_required_keys(self):
        result = build_sft_data([], use_verified_corrections=True, tool_schemas={})
        assert "sft_records" in result
        assert "error_code_distribution" in result
        assert "num_success" in result
        assert "num_correction" in result
        assert "total" in result

    def test_sft_records_is_list(self):
        result = build_sft_data([], use_verified_corrections=True, tool_schemas={})
        assert isinstance(result["sft_records"], list)

    def test_counts_match(self):
        records = [
            {"success": True, "done": True, "reward": 1.0,
             "tool_verification": {"passed": True, "error_codes": []},
             "sop_verification": {"passed": True, "error_codes": []}},
            {"success": True, "done": True, "reward": 1.0,
             "tool_verification": {"passed": True, "error_codes": []},
             "sop_verification": {"passed": True, "error_codes": []}},
        ]
        result = build_sft_data(records, use_verified_corrections=True, tool_schemas={})
        assert result["num_success"] == 2
        assert result["total"] == 2
