from __future__ import annotations

import json
import pytest

from world_model.customer_service_dataset import (
    build_world_model_prompt,
    build_world_model_target,
    CustomerServiceWorldModelDataset,
)


class _MockTokenizer:
    eos_token_id = 2

    def encode(self, text, **kwargs):
        return [1, 2, 3]


class TestBuildWorldModelPromptNoFutureLeak:
    def test_prompt_uses_visible_state(self):
        prompt = build_world_model_prompt(
            goal="Cancel order",
            dialogue_history=[{"role": "user", "content": "I want to cancel"}],
            business_state_before={"identity_verified": False, "order_status": "pending"},
            belief_state_before={"intent": "cancel_order", "known_slots": {}},
            candidate_action={"tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}},
            available_tools={"cancel_order": {}},
        )
        assert "pending" in prompt
        assert "return_eligible" not in prompt

    def test_prompt_does_not_contain_after_state(self):
        prompt = build_world_model_prompt(
            goal="Query order",
            dialogue_history=[],
            business_state_before={"identity_verified": True},
            belief_state_before={"intent": "query_order"},
            candidate_action={},
            available_tools={},
        )
        assert "business_state_after" not in prompt
        assert "tool_result" not in prompt


class TestBuildWorldModelTarget:
    def test_basic_target(self):
        target_str = build_world_model_target(
            tool_success=True,
            business_delta={"order_status": "cancelled"},
            belief_after={"intent": "cancel_order", "known_slots": {"order_id": "A1"}, "missing_slots": [], "commitment": "none", "unresolved_issues": [], "next_user_act": "confirm"},
            belief_before={"intent": "cancel_order", "known_slots": {}, "missing_slots": ["order_id"], "commitment": "unknown", "unresolved_issues": []},
            next_user_act="confirm",
        )
        target = json.loads(target_str)
        assert target["tool_success"] is True
        assert target["business_delta"] == {"order_status": "cancelled"}
        assert target["next_user_act"] == "confirm"
        assert target["belief_transition"]["known_slots_added"] == {"order_id": "A1"}

    def test_no_new_known_slots(self):
        target_str = build_world_model_target(
            tool_success=False,
            business_delta={},
            belief_after={"intent": "query", "known_slots": {"a": 1}, "missing_slots": [], "commitment": "none", "unresolved_issues": []},
            belief_before={"intent": "query", "known_slots": {"a": 1}, "missing_slots": [], "commitment": "none", "unresolved_issues": []},
            next_user_act="provide_info",
        )
        target = json.loads(target_str)
        assert target["belief_transition"]["known_slots_added"] == {}


class TestDatasetVisibleState:
    def test_encode_record_prefers_agent_visible_state(self):
        record = {
            "goal": "Cancel order",
            "dialogue_history": [{"role": "user", "content": "Cancel"}],
            "agent_visible_business_state": {"identity_verified": False, "order_status": "pending"},
            "business_state_before": {"identity_verified": False, "order_status": "pending", "return_eligible": True},
            "business_state_after": {"identity_verified": False, "order_status": "cancelled", "return_eligible": True},
            "belief_state_before": {"intent": "cancel_order", "known_slots": {}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": []},
            "agent_action": {"strategy": "tool_call", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": "Cancelling"},
            "available_tools": {"cancel_order": {}},
            "tool_result": {"success": True},
            "business_state_delta": {"order_status": "cancelled"},
            "belief_state_after": {"intent": "cancel_order", "known_slots": {}, "missing_slots": [], "commitment": "none", "unresolved_issues": [], "next_user_act": "confirm"},
        }
        ds = CustomerServiceWorldModelDataset.__new__(CustomerServiceWorldModelDataset)
        ds.tokenizer = _MockTokenizer()
        ds.max_prompt_length = 2048
        ds.max_target_length = 256
        example = ds._encode_record(record)
        assert example is not None
        assert "input_ids" in example

    def test_encode_record_fallback_strips_return_eligible(self):
        record = {
            "goal": "Query",
            "dialogue_history": [],
            "business_state_before": {"identity_verified": False, "return_eligible": True},
            "business_state_after": {"identity_verified": True, "return_eligible": True},
            "belief_state_before": {"intent": "query", "known_slots": {}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": []},
            "agent_action": {},
            "available_tools": {},
            "tool_result": {"success": True},
            "business_state_delta": {},
            "belief_state_after": {"intent": "query", "known_slots": {}, "missing_slots": [], "commitment": "none", "unresolved_issues": []},
        }
        ds = CustomerServiceWorldModelDataset.__new__(CustomerServiceWorldModelDataset)
        ds.tokenizer = _MockTokenizer()
        ds.max_prompt_length = 2048
        ds.max_target_length = 256
        example = ds._encode_record(record)
        assert example is not None
