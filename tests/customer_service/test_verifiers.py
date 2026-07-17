from __future__ import annotations

import json
import pytest

from customer_service.verifiers.tool_verifier import ToolVerifier
from customer_service.verifiers.sop_verifier import SOPVerifier
from customer_service.verifiers.outcome_verifier import OutcomeVerifier
from customer_service.schemas import AgentAction, BusinessState, ToolCall, OutcomeVerificationResult


TOOL_SCHEMAS = {
    "verify_customer": {
        "properties": {"customer_id": {"type": "string"}},
        "required": ["customer_id"],
        "business_preconditions": {},
    },
    "query_order": {
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "business_preconditions": {"identity_verified": True},
    },
    "cancel_order": {
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
        "business_preconditions": {"identity_verified": True},
    },
    "issue_refund": {
        "properties": {"order_id": {"type": "string"}, "amount": {"type": "number"}},
        "required": ["order_id"],
        "business_preconditions": {"identity_verified": True},
    },
}

SOP_RULES = {
    "cancel_order": {
        "preconditions": {"identity_verified": True, "order_status": {"in": ["pending", "processing"]}},
        "required_before": ["verify_customer"],
    },
    "issue_refund": {
        "preconditions": {"return_status": {"in": ["received", "approved"]}},
    },
}


class TestToolVerifier:
    def setup_method(self):
        self.verifier = ToolVerifier(tool_schemas=TOOL_SCHEMAS)

    def test_action_without_tool_passes(self):
        action = AgentAction(strategy="ask", tool_call=None, response="What?")
        result = self.verifier.verify(action)
        assert result.passed is True

    def test_unknown_tool_fails(self):
        action = AgentAction(
            strategy="test",
            tool_call=ToolCall(name="bad_tool", arguments={}),
            response="test",
        )
        result = self.verifier.verify(action)
        assert result.passed is False
        assert "UNKNOWN_TOOL" in result.error_codes

    def test_missing_required_param(self):
        action = AgentAction(
            strategy="verify",
            tool_call=ToolCall(name="verify_customer", arguments={}),
            response="test",
        )
        result = self.verifier.verify(action)
        assert result.passed is False
        assert "MISSING_REQUIRED_PARAM" in result.error_codes

    def test_valid_tool_call_passes(self):
        action = AgentAction(
            strategy="verify",
            tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}),
            response="test",
        )
        result = self.verifier.verify(action)
        assert result.passed is True

    def test_precondition_violation(self):
        action = AgentAction(
            strategy="query",
            tool_call=ToolCall(name="query_order", arguments={"order_id": "A1024"}),
            response="test",
        )
        state = BusinessState(identity_verified=False)
        result = self.verifier.verify(action, visible_business_state=state)
        assert result.passed is False
        assert "PRECONDITION_VIOLATION" in result.error_codes

    def test_execution_failure(self):
        tool_call = ToolCall(name="verify_customer", arguments={"customer_id": "C008"})
        result = self.verifier.verify_tool_execution(
            tool_call,
            {"success": False, "error_message": "Customer not found"},
        )
        assert result.passed is False
        assert "TOOL_EXECUTION_FAILED" in result.error_codes

    def test_execution_success(self):
        tool_call = ToolCall(name="verify_customer", arguments={"customer_id": "C008"})
        result = self.verifier.verify_tool_execution(
            tool_call,
            {"success": True, "result_data": {"identity_verified": True}},
        )
        assert result.passed is True


class TestSOPVerifier:
    def setup_method(self):
        self.verifier = SOPVerifier(rules=SOP_RULES)

    def test_no_tool_passes(self):
        action = AgentAction(strategy="ask", tool_call=None, response="ok")
        state = BusinessState()
        result = self.verifier.verify(action, business_state=state)
        assert result.passed is True

    def test_precondition_met(self):
        action = AgentAction(
            strategy="cancel",
            tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1"}),
            response="test",
        )
        state = BusinessState(identity_verified=True, order_status="pending")
        history = [{"tool_call": {"name": "verify_customer", "arguments": {}}}]
        result = self.verifier.verify(action, business_state=state, action_history=history)
        assert result.passed is True

    def test_precondition_not_met(self):
        action = AgentAction(
            strategy="cancel",
            tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1"}),
            response="test",
        )
        state = BusinessState(identity_verified=False, order_status="shipped")
        result = self.verifier.verify(action, business_state=state)
        assert result.passed is False
        assert "SOP_PRECONDITION_NOT_MET" in result.error_codes

    def test_missing_prerequisite(self):
        action = AgentAction(
            strategy="cancel",
            tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1"}),
            response="test",
        )
        state = BusinessState(identity_verified=True, order_status="pending")
        result = self.verifier.verify(action, business_state=state, action_history=[])
        assert result.passed is False
        assert "SOP_MISSING_PREREQUISITE" in result.error_codes

    def test_unknown_tool_passes(self):
        action = AgentAction(
            strategy="test",
            tool_call=ToolCall(name="some_other_tool", arguments={}),
            response="test",
        )
        state = BusinessState()
        result = self.verifier.verify(action, business_state=state)
        assert result.passed is True


class TestOutcomeVerifier:
    def test_all_conditions_met(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"order_status": "cancelled"})
        state = BusinessState(order_status="cancelled")
        result = verifier.verify("T001", state)
        assert result.task_success is True
        assert result.goal_progress == 1.0

    def test_partial_conditions(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"order_status": "cancelled", "refund_status": "issued"})
        state = BusinessState(order_status="cancelled", refund_status="not_started")
        result = verifier.verify("T001", state)
        assert result.task_success is False
        assert result.goal_progress == 0.5
        assert "refund_status" in result.remaining_conditions

    def test_no_conditions(self):
        verifier = OutcomeVerifier()
        state = BusinessState()
        result = verifier.verify("nonexistent", state)
        assert result.task_success is False

    def test_list_condition(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"order_status": {"in": ["cancelled", "refunded"]}})
        state = BusinessState(order_status="cancelled")
        result = verifier.verify("T001", state)
        assert result.task_success is True

    def test_deterministic(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"order_status": "cancelled"})
        state = BusinessState(order_status="shipped")
        r1 = verifier.verify("T001", state)
        r2 = verifier.verify("T001", state)
        assert r1.task_success == r2.task_success
        assert r1.error_codes if hasattr(r1, 'error_codes') else True
        assert r1.remaining_conditions == r2.remaining_conditions
