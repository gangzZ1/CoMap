from __future__ import annotations

import json
import pytest

from customer_service.schemas import BusinessState
from customer_service.verifiers.outcome_verifier import OutcomeVerifier
from integrations.tau3.environment_adapter import Tau3EnvironmentAdapter


SAMPLE_DB = {
    "C008": {
        "identity_verified": False,
        "order_id": "A1024",
        "order_status": "pending",
        "payment_status": "paid",
        "return_eligible": True,
        "return_status": "approved",
        "refund_status": "not_started",
    }
}


class TestOutcomeVerifierInRollout:
    def test_cancel_order_success(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"order_status": "cancelled"})
        state = BusinessState(order_status="cancelled")
        result = verifier.verify("T001", state)
        assert result.task_success is True

    def test_cancel_order_incomplete(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"order_status": "cancelled"})
        state = BusinessState(order_status="pending")
        result = verifier.verify("T001", state)
        assert result.task_success is False
        assert "order_status" in result.remaining_conditions

    def test_refund_success(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"refund_status": "issued"})
        state = BusinessState(refund_status="issued")
        result = verifier.verify("T001", state)
        assert result.task_success is True

    def test_query_order_success(self):
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"identity_verified": True})
        state = BusinessState(identity_verified=True)
        result = verifier.verify("T001", state)
        assert result.task_success is True

    def test_full_cancel_flow(self):
        env = Tau3EnvironmentAdapter()
        env.reset("T001", "Cancel order", SAMPLE_DB)
        from customer_service.schemas import AgentAction, ToolCall
        env.execute_tool(AgentAction(strategy="v", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}), response="v"))
        env.execute_tool(AgentAction(strategy="c", tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1024"}), response="c"))
        final_state = env.get_business_state("C008")
        verifier = OutcomeVerifier()
        verifier.register_task_goal("T001", {"order_status": "cancelled"})
        result = verifier.verify("T001", final_state)
        assert result.task_success is True
