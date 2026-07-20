from __future__ import annotations

import json
import pytest

from customer_service.schemas import AgentAction, BusinessState, BeliefState, ToolCall
from customer_service.belief_tracker import BeliefTracker
from integrations.tau3.environment_adapter import Tau3EnvironmentAdapter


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


class TestEnvironmentExportImport:
    def test_export_import_roundtrip(self):
        env = Tau3EnvironmentAdapter()
        env.reset("T001", "Cancel order", SAMPLE_DB)
        env.execute_tool(AgentAction(strategy="v", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}), response="v"))
        assert env.get_business_state("C008").identity_verified is True
        assert env.step_count == 1

        state = env.export_state()
        assert state["task_id"] == "T001"
        assert state["goal"] == "Cancel order"
        assert state["step_count"] == 1
        assert state["finished"] is False
        assert state["db"]["C008"]["identity_verified"] is True

        env.reset("T002", "Other task", {"C999": {"identity_verified": False}})
        assert env.step_count == 0

        env.import_state(state)
        assert env._current_task_id == "T001"
        assert env._current_goal == "Cancel order"
        assert env.step_count == 1
        assert env.get_business_state("C008").identity_verified is True

    def test_import_restores_db(self):
        env = Tau3EnvironmentAdapter()
        env.reset("T001", "Cancel order", SAMPLE_DB)
        state_before = env.export_state()

        env.execute_tool(AgentAction(strategy="v", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}), response="v"))
        env.execute_tool(AgentAction(strategy="c", tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1024"}), response="c"))
        assert env.get_business_state("C008").order_status == "cancelled"

        env.import_state(state_before)
        assert env.get_business_state("C008").identity_verified is False
        assert env.get_business_state("C008").order_status == "pending"

    def test_correction_replay_with_export_import(self):
        env = Tau3EnvironmentAdapter()
        env.reset("T001", "Cancel order", SAMPLE_DB)

        env.execute_tool(AgentAction(strategy="v", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}), response="v"))
        saved = env.export_state()

        bad_action = AgentAction(strategy="bad", tool_call=ToolCall(name="cancel_order", arguments={}), response="bad")
        tool_result = env.execute_tool(bad_action)
        assert not tool_result.success

        env.import_state(saved)
        good_action = AgentAction(strategy="correct", tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1024"}), response="correct")
        tool_result = env.execute_tool(good_action)
        assert tool_result.success
        assert env.get_business_state("C008").order_status == "cancelled"


class TestBeliefBeforeAfter:
    def test_belief_before_captured_correctly(self):
        tracker = BeliefTracker(
            sop_rules={"cancel_order": {"preconditions": {"identity_verified": True}}},
        )
        belief = BeliefTracker.compute_initial_belief(
            "Cancel order A1024",
            known_slots={"customer_id": "C008", "order_id": "A1024"},
        )
        assert belief.intent == "cancel_order"
        before = belief.model_dump()
        assert before["intent"] == "cancel_order"
        assert "customer_id" in before["known_slots"]

    def test_belief_updates_with_tool(self):
        tracker = BeliefTracker(
            sop_rules={"cancel_order": {"preconditions": {"identity_verified": True}}},
        )
        belief = BeliefTracker.compute_initial_belief(
            "Cancel order A1024",
            known_slots={"customer_id": "C008", "order_id": "A1024"},
        )
        before = belief.model_dump()
        updated = tracker.update(
            belief,
            tool_result={"success": True, "result_data": {"identity_verified": True}},
        )
        after = updated.model_dump()
        assert after["known_slots"]["identity_verified"] is True
        assert before["known_slots"].get("identity_verified") is None

    def test_belief_sequence_in_simulated_rollout(self):
        env = Tau3EnvironmentAdapter()
        env.reset("T001", "Cancel order", SAMPLE_DB)
        tracker = BeliefTracker(
            sop_rules={"cancel_order": {"preconditions": {"identity_verified": True}}},
        )

        belief = BeliefTracker.compute_initial_belief("Cancel order", known_slots={"customer_id": "C008", "order_id": "A1024"})
        beliefs = []

        beliefs.append(("before_step0", belief.model_dump()))

        action1 = AgentAction(strategy="v", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C008"}), response="v")
        env.execute_tool(action1)
        belief = tracker.update(belief, tool_result={"success": True, "result_data": {"identity_verified": True}})
        beliefs.append(("after_step0", belief.model_dump()))

        assert beliefs[0][1]["known_slots"].get("identity_verified") is None
        assert beliefs[1][1]["known_slots"]["identity_verified"] is True
