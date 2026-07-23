from __future__ import annotations

import json
import pytest

from integrations.mock_retail.environment import MockRetailEnvironment, RETAIL_TOOLS
from integrations.mock_retail.user_simulator import MockRetailUserSimulator
from customer_service.schemas import AgentAction, BusinessState
from customer_service.interfaces import CustomerServiceEnvironment
from customer_service.verifiers import OutcomeVerifier


class TestMockRetailEnvironment:
    def test_reset(self):
        env = MockRetailEnvironment()
        result = env.reset("T1", "Cancel order A1", {"C1": {"identity_verified": False, "order_id": "A1", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}})
        assert result["task_id"] == "T1"

    def test_step_is_execute_tool(self):
        env = MockRetailEnvironment()
        env.reset("T1", "Verify", {"C1": {"identity_verified": False, "order_id": "A1", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}})
        action = AgentAction(strategy="verify", tool_call={"name": "verify_customer", "arguments": {"customer_id": "C1"}}, response="Verifying.")
        result = env.step(action)
        assert result.success

    def test_visible_state_excludes_return_eligible(self):
        env = MockRetailEnvironment()
        env.reset("T1", "Query", {"C1": {"identity_verified": True, "order_id": "A1", "order_status": "shipped", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}})
        visible = env.get_visible_business_state("C1")
        assert visible["identity_verified"] is True
        assert "return_eligible" not in visible

    def test_full_state_includes_return_eligible(self):
        env = MockRetailEnvironment()
        env.reset("T1", "Query", {"C1": {"identity_verified": True, "order_id": "A1", "order_status": "shipped", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}})
        full = env.get_full_business_state("C1")
        assert full.return_eligible is True

    def test_export_import_roundtrip(self):
        env = MockRetailEnvironment()
        env.reset("T1", "Cancel", {"C1": {"identity_verified": False, "order_id": "A1", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}})
        action = AgentAction(strategy="verify", tool_call={"name": "verify_customer", "arguments": {"customer_id": "C1"}}, response="Verifying.")
        env.execute_tool(action)
        state = env.export_state()
        assert state["db"]["C1"]["identity_verified"] is True

        env2 = MockRetailEnvironment()
        env2.import_state(state)
        state2 = env2.export_state()
        assert state2["db"]["C1"]["identity_verified"] is True
        assert state2["step_count"] == 1

    def test_implements_protocol(self):
        env = MockRetailEnvironment()
        assert isinstance(env, CustomerServiceEnvironment)


class TestMockRetailUserSimulator:
    def test_reset(self):
        sim = MockRetailUserSimulator(intent="query_order", customer_id="C1", order_id="A1")
        utterance = sim.reset()
        assert "A1" in utterance
        assert not sim.is_finished

    def test_task_complete_query(self):
        sim = MockRetailUserSimulator(intent="query_order", customer_id="C1", order_id="A1")
        sim.reset()
        response = sim.respond("Here is the info.", tool_result={"success": True, "tool_name": "query_order", "result_data": {"order_status": "shipped"}})
        assert sim.is_finished
        assert sim.is_satisfied

    def test_task_complete_cancel(self):
        sim = MockRetailUserSimulator(intent="cancel_order", customer_id="C1", order_id="A1")
        sim.reset()
        response = sim.respond("Cancelled.", tool_result={"success": True, "tool_name": "cancel_order", "result_data": {"order_status": "cancelled"}})
        assert sim.is_finished
        assert sim.is_satisfied

    def test_get_load_state(self):
        sim = MockRetailUserSimulator(intent="query_order", customer_id="C1", order_id="A1")
        sim.reset()
        sim.respond("Checking...", tool_result={"success": False, "tool_name": "none", "result_data": {}})
        state = sim.get_state()
        assert state["turn_count"] == 1
        sim2 = MockRetailUserSimulator(intent="query_order", customer_id="C1", order_id="A1")
        sim2.load_state(state)
        assert sim2.is_finished == sim.is_finished


class TestTasksJson:
    def test_tasks_file_loads(self):
        from pathlib import Path
        tasks_path = Path("comap/integrations/mock_retail/tasks.json")
        with open(tasks_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert "train" in data
        assert "validation" in data
        assert "test" in data

    def test_train_20_tasks(self):
        from pathlib import Path
        tasks_path = Path("comap/integrations/mock_retail/tasks.json")
        with open(tasks_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["train"]) == 20

    def test_validation_5_tasks(self):
        from pathlib import Path
        tasks_path = Path("comap/integrations/mock_retail/tasks.json")
        with open(tasks_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["validation"]) == 5

    def test_test_5_tasks(self):
        from pathlib import Path
        tasks_path = Path("comap/integrations/mock_retail/tasks.json")
        with open(tasks_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        assert len(data["test"]) == 5

    def test_no_task_id_overlap(self):
        from pathlib import Path
        tasks_path = Path("comap/integrations/mock_retail/tasks.json")
        with open(tasks_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        all_ids = set()
        for split in ("train", "validation", "test"):
            for t in data[split]:
                tid = t["task_id"]
                assert tid not in all_ids, f"Duplicate task_id: {tid}"
                all_ids.add(tid)

    def test_each_task_has_required_fields(self):
        from pathlib import Path
        tasks_path = Path("comap/integrations/mock_retail/tasks.json")
        with open(tasks_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        required = {"task_id", "goal", "intent", "customer_id", "order_id", "initial_db"}
        for split in ("train", "validation", "test"):
            for t in data[split]:
                assert required.issubset(set(t.keys())), f"Missing fields in {t['task_id']}"


class TestRuleBasedRollout:
    def test_full_rollout_query_order(self):
        from training.run_customer_rollout import rollout_rule_based
        env = MockRetailEnvironment()
        tasks = [
            {"task_id": "T1", "goal": "Query order A1", "intent": "query_order", "customer_id": "C1", "order_id": "A1",
             "initial_db": {"C1": {"identity_verified": False, "order_id": "A1", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
        ]
        config = {"tools": RETAIL_TOOLS, "rollout": {"max_steps": 10}}
        records = rollout_rule_based(env, tasks, config, output_dir="test_output_rollout")
        assert len(records) > 0
        assert records[-1]["done"] is True
        assert records[-1]["success"] is True

    def test_full_rollout_cancel_order(self):
        from training.run_customer_rollout import rollout_rule_based
        env = MockRetailEnvironment()
        tasks = [
            {"task_id": "T2", "goal": "Cancel order A2", "intent": "cancel_order", "customer_id": "C2", "order_id": "A2",
             "initial_db": {"C2": {"identity_verified": False, "order_id": "A2", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
        ]
        config = {"tools": RETAIL_TOOLS, "rollout": {"max_steps": 10}}
        records = rollout_rule_based(env, tasks, config, output_dir="test_output_rollout")
        assert len(records) > 0
        assert records[-1]["done"] is True
        assert records[-1]["success"] is True

    def test_full_rollout_return_order(self):
        from training.run_customer_rollout import rollout_rule_based
        env = MockRetailEnvironment()
        tasks = [
            {"task_id": "T3", "goal": "Return order A3", "intent": "return_order", "customer_id": "C3", "order_id": "A3",
             "initial_db": {"C3": {"identity_verified": False, "order_id": "A3", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "approved", "refund_status": "not_started"}}},
        ]
        config = {"tools": RETAIL_TOOLS, "rollout": {"max_steps": 10}}
        records = rollout_rule_based(env, tasks, config, output_dir="test_output_rollout")
        assert len(records) > 0
        assert records[-1]["done"] is True
        assert records[-1]["success"] is True

    def test_trajectory_source_is_mock_retail(self):
        from training.run_customer_rollout import rollout_rule_based
        env = MockRetailEnvironment()
        tasks = [
            {"task_id": "T1", "goal": "Query order A1", "intent": "query_order", "customer_id": "C1", "order_id": "A1",
             "initial_db": {"C1": {"identity_verified": False, "order_id": "A1", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
        ]
        config = {"tools": RETAIL_TOOLS, "rollout": {"max_steps": 10}}
        records = rollout_rule_based(env, tasks, config, output_dir="test_output_rollout")
        assert records[0]["trajectory_source"] == "mock_retail"


class TestCorrectionReplayWithGoalProgress:
    def test_correction_replay_checks_correction_valid(self):
        from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
        from integrations.mock_retail.user_simulator import MockRetailUserSimulator
        from customer_service.belief_tracker import BeliefTracker

        env = MockRetailEnvironment()
        env.reset("T1", "Cancel order A1", {"C1": {"identity_verified": False, "order_id": "A1", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}})
        cust = MockRetailUserSimulator(intent="cancel_order", customer_id="C1", order_id="A1")
        cust.reset()
        from customer_service.verifiers import ToolVerifier, SOPVerifier
        tv = ToolVerifier(tool_schemas=RETAIL_TOOLS)
        sv = SOPVerifier()
        belief = BeliefTracker.compute_initial_belief("Cancel order A1", known_slots={"customer_id": "C1"})
        from customer_service.replay.snapshot import ReplaySnapshot
        snap = ReplaySnapshot.capture(
            task_id="T1", episode_id="T1", step_id=0,
            env=env, user_simulator=cust,
            belief_state=belief.model_dump(),
            dialogue_history=[{"role": "user", "content": "Cancel order A1"}],
        )

        original = {"strategy": "ask_info", "tool_call": None, "response": "How can I help you?"}
        correction = {"strategy": "verify", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C1"}}, "response": "Let me verify you first."}
        result = compare_actions_from_same_snapshot(
            snapshot=snap,
            original_action=original,
            correction_action=correction,
            env=env, user_simulator=cust,
            tool_verifier=tv, sop_verifier=sv,
            goal_conditions={"identity_verified": True},
            task_id="T1", customer_id="C1",
            tool_schemas=RETAIL_TOOLS,
        )
        assert result.correction_valid is True


class TestOutcomeVerifierGoalConditions:
    def test_query_order_goal(self):
        ov = OutcomeVerifier()
        ov.register_task_goal("T1", {"identity_verified": True})
        state = BusinessState(identity_verified=True, order_id="A1", order_status="shipped")
        result = ov.verify("T1", state)
        assert result.task_success is True

    def test_cancel_order_goal(self):
        ov = OutcomeVerifier()
        ov.register_task_goal("T2", {"order_status": "cancelled"})
        state = BusinessState(customer_id="C2", identity_verified=True, order_id="A2", order_status="cancelled")
        result = ov.verify("T2", state)
        assert result.task_success is True

    def test_return_order_goal(self):
        ov = OutcomeVerifier()
        ov.register_task_goal("T3", {"refund_status": "issued"})
        state = BusinessState(customer_id="C3", identity_verified=True, order_id="A3", refund_status="issued")
        result = ov.verify("T3", state)
        assert result.task_success is True

    def test_goal_progress_partial(self):
        ov = OutcomeVerifier()
        ov.register_task_goal("T4", {"identity_verified": True, "order_status": "cancelled"})
        state = BusinessState(identity_verified=True, order_id="A4", order_status="pending")
        result = ov.verify("T4", state)
        assert result.task_success is False
        assert result.goal_progress == pytest.approx(0.5)
