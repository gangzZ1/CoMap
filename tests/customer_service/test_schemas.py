from __future__ import annotations

import json
import pytest

from customer_service.schemas import (
    AgentAction,
    BeliefState,
    BusinessState,
    ToolCall,
    ToolResult,
    VerificationResult,
    OutcomeVerificationResult,
    parse_agent_action,
    parse_business_state,
    parse_belief_state,
    CustomerServiceStepRecord,
    SCHEMA_VERSION,
)


class TestAgentAction:
    def test_valid_action_with_tool(self):
        raw = json.dumps({
            "strategy": "verify identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C008"}},
            "response": "Please confirm your information.",
        })
        action, error = parse_agent_action(raw)
        assert error is None
        assert action is not None
        assert action.strategy == "verify identity"
        assert action.tool_call.name == "verify_customer"
        assert action.tool_call.arguments["customer_id"] == "C008"
        assert action.response == "Please confirm your information."

    def test_valid_action_without_tool(self):
        raw = json.dumps({
            "strategy": "ask for details",
            "tool_call": None,
            "response": "Could you tell me more?",
        })
        action, error = parse_agent_action(raw)
        assert error is None
        assert action.tool_call is None

    def test_invalid_json(self):
        action, error = parse_agent_action("not json at all")
        assert action is None
        assert "JSON parse error" in error

    def test_missing_strategy(self):
        raw = json.dumps({
            "tool_call": None,
            "response": "Hello",
        })
        action, error = parse_agent_action(raw)
        assert action is None
        assert "Schema validation error" in error

    def test_missing_response(self):
        raw = json.dumps({
            "strategy": "test",
            "tool_call": None,
        })
        action, error = parse_agent_action(raw)
        assert action is None

    def test_tool_name_must_be_lowercase(self):
        raw = json.dumps({
            "strategy": "test",
            "tool_call": {"name": "Verify_Customer", "arguments": {}},
            "response": "test",
        })
        action, error = parse_agent_action(raw)
        assert action is None
        assert "lowercase" in error

    def test_extra_fields_rejected(self):
        raw = json.dumps({
            "strategy": "test",
            "tool_call": None,
            "response": "test",
            "extra_field": "not_allowed",
        })
        action, error = parse_agent_action(raw)
        assert action is None


class TestBusinessState:
    def test_default_values(self):
        state = BusinessState()
        assert state.identity_verified is False
        assert state.customer_id is None
        assert state.order_status is None

    def test_from_dict(self):
        data = {
            "customer_id": "C008",
            "identity_verified": True,
            "order_id": "A1024",
            "order_status": "shipped",
        }
        state, error = parse_business_state(json.dumps(data))
        assert error is None
        assert state.customer_id == "C008"
        assert state.identity_verified is True

    def test_invalid_json(self):
        state, error = parse_business_state("not json")
        assert state is None
        assert "JSON parse error" in error


class TestBeliefState:
    def test_default_values(self):
        state = BeliefState()
        assert state.commitment == "unknown"
        assert state.known_slots == {}
        assert state.missing_slots == []

    def test_from_dict(self):
        data = {
            "intent": "cancel_order",
            "known_slots": {"order_id": "A1024"},
            "missing_slots": ["verified_email"],
            "commitment": "unknown",
            "unresolved_issues": [],
        }
        state, error = parse_belief_state(json.dumps(data))
        assert error is None
        assert state.intent == "cancel_order"


class TestStepRecord:
    def test_to_dict_has_schema_version(self):
        record = CustomerServiceStepRecord(
            task_name="tau3_retail",
            task_id="T001",
            episode_id="T001",
            round_id=0,
            step_id=0,
            goal="Cancel order A1024",
            dialogue_history=[],
            agent_action={"strategy": "test", "tool_call": None, "response": "test"},
            tool_result=None,
            business_state_before={},
            business_state_after={},
            business_state_delta={},
            belief_state_before={},
            belief_state_after={},
            reward=0.0,
            done=False,
            success=False,
            policy_ckpt="base",
        )
        d = record.to_dict()
        assert d["schema_version"] == SCHEMA_VERSION
        assert d["task_name"] == "tau3_retail"


class TestVerificationResult:
    def test_passed(self):
        r = VerificationResult(passed=True, error_codes=[], details=[])
        assert r.passed is True
        assert r.error_codes == []

    def test_failed(self):
        r = VerificationResult(passed=False, error_codes=["UNKNOWN_TOOL"], details=["Tool 'foo' not found."])
        assert r.passed is False
        assert len(r.error_codes) == 1


class TestOutcomeVerificationResult:
    def test_success(self):
        r = OutcomeVerificationResult(
            task_success=True, goal_progress=1.0,
            satisfied_conditions=["order_status"], remaining_conditions=[],
        )
        assert r.task_success is True
        assert r.goal_progress == 1.0
