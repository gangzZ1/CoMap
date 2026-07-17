from __future__ import annotations

import json
import pytest

from integrations.tau3.environment_adapter import Tau3EnvironmentAdapter, RETAIL_TOOLS
from integrations.tau3.customer_agent import Tau3CustomerAgent
from customer_service.schemas import AgentAction, ToolCall, BusinessState


SAMPLE_DB = {
    "C008": {
        "identity_verified": False,
        "order_id": "A1024",
        "order_status": "pending",
        "payment_status": "paid",
        "return_eligible": True,
        "return_status": "not_started",
        "refund_status": "not_started",
    }
}


class TestTau3EnvironmentAdapter:
    def setup_method(self):
        self.env = Tau3EnvironmentAdapter(domain="retail")
        self.env.reset("T001", "Cancel order A1024 for customer C008", SAMPLE_DB)

    def test_initial_state(self):
        state = self.env.get_business_state("C008")
        assert state.identity_verified is False
        assert state.order_status == "pending"

    def test_visible_state_hides_return_eligible(self):
        visible = self.env.get_agent_visible_state("C008")
        assert visible.return_eligible is None

    def test_verify_customer(self):
        action = AgentAction(
            strategy="verify",
            tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}),
            response="Please verify.",
        )
        result = self.env.execute_tool(action)
        assert result.success is True
        state = self.env.get_business_state("C008")
        assert state.identity_verified is True

    def test_query_order_without_verification(self):
        action = AgentAction(
            strategy="query",
            tool_call=ToolCall(name="query_order", arguments={"order_id": "A1024"}),
            response="Let me check.",
        )
        result = self.env.execute_tool(action)
        assert result.success is False
        assert "Identity not verified" in result.error_message

    def test_query_order_after_verification(self):
        self.env.execute_tool(AgentAction(
            strategy="verify",
            tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}),
            response="verify",
        ))
        action = AgentAction(
            strategy="query",
            tool_call=ToolCall(name="query_order", arguments={"order_id": "A1024"}),
            response="check order",
        )
        result = self.env.execute_tool(action)
        assert result.success is True
        assert result.result_data["order_id"] == "A1024"

    def test_cancel_order_after_verification(self):
        self.env.execute_tool(AgentAction(
            strategy="verify",
            tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}),
            response="verify",
        ))
        action = AgentAction(
            strategy="cancel",
            tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1024"}),
            response="cancelling",
        )
        result = self.env.execute_tool(action)
        assert result.success is True
        assert result.result_data["order_status"] == "cancelled"

    def test_cancel_shipped_order_fails(self):
        shipped_db = {"C008": {**SAMPLE_DB["C008"], "identity_verified": True, "order_status": "shipped"}}
        self.env.reset("T001", "Cancel order", shipped_db)
        action = AgentAction(
            strategy="cancel",
            tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1024"}),
            response="cancel",
        )
        result = self.env.execute_tool(action)
        assert result.success is False

    def test_snapshot_restore(self):
        self.env.execute_tool(AgentAction(
            strategy="verify",
            tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}),
            response="verify",
        ))
        assert self.env.get_business_state("C008").identity_verified is True
        snap = self.env.save_snapshot()
        self.env.execute_tool(AgentAction(
            strategy="cancel",
            tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1024"}),
            response="cancel",
        ))
        assert self.env.get_business_state("C008").order_status == "cancelled"
        self.env.restore_snapshot(snap)
        assert self.env.get_business_state("C008").order_status == "pending"

    def test_unknown_customer(self):
        action = AgentAction(
            strategy="verify",
            tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C999"}),
            response="verify",
        )
        result = self.env.execute_tool(action)
        assert result.success is False

    def test_no_tool_action(self):
        action = AgentAction(strategy="ask", tool_call=None, response="How can I help?")
        result = self.env.execute_tool(action)
        assert result.success is True


class TestTau3CustomerAgent:
    def test_query_order_flow(self):
        agent = Tau3CustomerAgent(intent="query_order", customer_id="C008", order_id="A1024", seed=42)
        utterance = agent.reset()
        assert "order" in utterance.lower() or "status" in utterance.lower()

    def test_cancel_order_flow(self):
        agent = Tau3CustomerAgent(intent="cancel_order", customer_id="C008", order_id="A1024")
        utterance = agent.reset()
        assert "cancel" in utterance.lower()

    def test_return_order_flow(self):
        agent = Tau3CustomerAgent(intent="return_order", customer_id="C008", order_id="A1024")
        utterance = agent.reset()
        assert "return" in utterance.lower()

    def test_respond_to_info_request(self):
        agent = Tau3CustomerAgent(intent="cancel_order", customer_id="C008", order_id="A1024")
        agent.reset()
        response = agent.respond("Can you provide your customer ID?")
        assert "C008" in response

    def test_task_complete(self):
        agent = Tau3CustomerAgent(intent="cancel_order", customer_id="C008", order_id="A1024")
        agent.reset()
        response = agent.respond(
            "Your order has been cancelled.",
            tool_result={"success": True, "tool_name": "cancel_order", "result_data": {"order_status": "cancelled"}},
        )
        assert agent.is_finished
        assert agent.is_satisfied

    def test_max_turns(self):
        agent = Tau3CustomerAgent(intent="query_order", customer_id="C008", order_id="A1024", max_turns=2, seed=42)
        agent.reset()
        agent.respond("Let me check.")
        agent.respond("Still checking...")
        assert agent.is_finished
        assert not agent.is_satisfied
