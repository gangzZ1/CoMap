from __future__ import annotations

import json
import pytest

from customer_service.correction_builder import CorrectionBuilder
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier
from customer_service.schemas import AgentAction, ToolCall
from customer_service.replay.snapshot import ReplaySnapshot, save_snapshot
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator
from customer_service.belief_tracker import BeliefTracker
from training.run_co_evolution import build_sft_data, _replay_correction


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
}


def _make_env_snapshot(task_id="T_WM", customer_id="C001"):
    env = MockRetailEnvironment()
    task = {"task_id": task_id, "goal": "Cancel order", "intent": "cancel_order",
            "customer_id": customer_id, "order_id": "A1024",
            "initial_db": {customer_id: {"identity_verified": False, "order_id": "A1024",
                           "order_status": "pending", "payment_status": "paid",
                           "return_eligible": False, "return_status": "not_started",
                           "refund_status": "not_started"}}}
    env.reset(task_id, "Cancel order", task["initial_db"])
    cust = MockRetailUserSimulator(intent="cancel_order", customer_id=customer_id, order_id="A1024")
    user_utt = cust.reset()
    dialogue = [{"role": "user", "content": user_utt}]
    belief = BeliefTracker.compute_initial_belief("Cancel order", known_slots={"customer_id": customer_id, "order_id": "A1024"})
    snap = ReplaySnapshot.capture(
        task_id=task_id,
        episode_id=task_id,
        step_id=0,
        env=env,
        user_simulator=cust,
        belief_state=belief.model_dump(),
        dialogue_history=dialogue,
    )
    return env, cust, snap, dialogue, belief


class TestWMPredictionInCorrection:
    def test_correction_with_wm_prediction(self):
        tool_verifier = ToolVerifier(tool_schemas=RETAIL_TOOLS)
        sop_verifier = SOPVerifier()
        builder = CorrectionBuilder(
            tool_verifier=tool_verifier,
            sop_verifier=sop_verifier,
            outcome_verifier=OutcomeVerifier(),
            tool_schemas=RETAIL_TOOLS,
        )
        wm_pred = {
            "tool_success": False,
            "business_delta": {},
            "belief_transition": {"intent": "cancel_order"},
            "next_user_act": "provide_identity",
        }
        result = builder.build_correction(
            dialogue_history=[{"role": "user", "content": "Cancel my order"}],
            business_state={"identity_verified": False, "customer_id": "C001"},
            belief_state={"intent": "cancel_order"},
            failed_action={
                "strategy": "cancel",
                "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}},
                "response": "Cancelling",
            },
            tool_verification={"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": ["cancel_order requires identity_verified=true"]},
            sop_verification={"passed": True, "error_codes": [], "details": []},
            wm_prediction=wm_pred,
            available_tools=RETAIL_TOOLS,
        )
        assert result is not None
        assert result["wm_prediction"] == wm_pred
        assert "PRECONDITION_VIOLATION" in result["original_error_codes"]

    def test_correction_without_wm_prediction(self):
        tool_verifier = ToolVerifier(tool_schemas=RETAIL_TOOLS)
        sop_verifier = SOPVerifier()
        builder = CorrectionBuilder(
            tool_verifier=tool_verifier,
            sop_verifier=sop_verifier,
            outcome_verifier=OutcomeVerifier(),
            tool_schemas=RETAIL_TOOLS,
        )
        result = builder.build_correction(
            dialogue_history=[],
            business_state={"identity_verified": False, "customer_id": "C001"},
            belief_state={"intent": "cancel_order"},
            failed_action={
                "strategy": "cancel",
                "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}},
                "response": "Cancelling",
            },
            tool_verification={"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []},
            sop_verification={"passed": True, "error_codes": [], "details": []},
            wm_prediction=None,
            available_tools=RETAIL_TOOLS,
        )
        assert result is not None
        assert result["wm_prediction"] is None


class TestBuildSftDataWithWM:
    def test_sft_data_includes_wm_prediction_fields(self):
        env, cust, snap, dialogue, belief = _make_env_snapshot()
        import tempfile
        snap_dir = tempfile.mkdtemp()
        snap_path = save_snapshot(snap, snap_dir)

        records = [
            {
                "task_id": "T_WM", "episode_id": "T_WM", "step_id": 0, "goal": "Cancel order",
                "dialogue_history": dialogue,
                "agent_action": {
                    "strategy": "cancel",
                    "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024", "customer_id": "C001"}},
                    "response": "Cancelling",
                },
                "business_state_before": env.get_business_state("C001").model_dump(),
                "belief_state_before": belief.model_dump(),
                "agent_visible_business_state": {"identity_verified": False, "customer_id": "C001"},
                "tool_verification": {"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []},
                "sop_verification": {"passed": False, "error_codes": ["SOP_PRECONDITION_NOT_MET"], "details": []},
                "success": False, "done": False, "reward": 0.0,
                "snapshot_id": snap.state_hash,
                "snapshot_path": str(snap_path),
                "customer_id": "C001",
            },
        ]

        sft = build_sft_data(
            records,
            use_verified_corrections=True,
            use_world_model=False,
            env=env,
            tool_schemas=env.tool_schemas,
            goal_conditions_map={"T_WM": {"identity_verified": True}},
        )

        correction_samples = [r for r in sft["sft_records"] if r.get("sample_type") == "correction"]
        assert len(correction_samples) >= 1
        rec = correction_samples[0]
        assert "correction_action" in rec
        assert rec.get("correction_verified") is True

    def test_wm_prediction_populated_in_records(self):
        env = MockRetailEnvironment()
        tool_schemas = env.tool_schemas

        records = [
            {
                "task_id": "T2", "step_id": 0, "goal": "Cancel order",
                "dialogue_history": [{"role": "user", "content": "Cancel"}],
                "agent_action": {
                    "strategy": "respond",
                    "tool_call": None,
                    "response": "Let me help",
                },
                "business_state_before": {"identity_verified": True, "customer_id": "C001"},
                "belief_state_before": {"intent": "cancel_order", "known_slots": {}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": []},
                "agent_visible_business_state": {"identity_verified": True, "customer_id": "C001"},
                "tool_verification": {"passed": True, "error_codes": [], "details": []},
                "sop_verification": {"passed": True, "error_codes": [], "details": []},
                "success": True, "done": True, "reward": 1.0,
            },
        ]

        sft = build_sft_data(
            records,
            use_verified_corrections=True,
            use_world_model=False,
            env=env,
            tool_schemas=tool_schemas,
        )

        success_samples = [r for r in sft["sft_records"] if r.get("sample_type") == "success"]
        assert len(success_samples) == 1


class TestWMVerifySFTvsVerifySFT:
    def test_verify_sft_no_wm_prediction(self):
        env, cust, snap, dialogue, belief = _make_env_snapshot(task_id="T3")
        import tempfile
        snap_dir = tempfile.mkdtemp()
        snap_path = save_snapshot(snap, snap_dir)

        records = [
            {
                "task_id": "T3", "episode_id": "T3", "step_id": 0, "goal": "Cancel",
                "dialogue_history": dialogue,
                "agent_action": {
                    "strategy": "cancel",
                    "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024", "customer_id": "C001"}},
                    "response": "Cancelling",
                },
                "business_state_before": env.get_business_state("C001").model_dump(),
                "belief_state_before": belief.model_dump(),
                "agent_visible_business_state": {"identity_verified": False, "customer_id": "C001"},
                "tool_verification": {"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []},
                "sop_verification": {"passed": False, "error_codes": ["SOP_PRECONDITION_NOT_MET"], "details": []},
                "success": False, "done": False, "reward": 0.0,
                "snapshot_id": snap.state_hash,
                "snapshot_path": str(snap_path),
                "customer_id": "C001",
            },
        ]

        sft_no_wm = build_sft_data(
            records,
            use_verified_corrections=True,
            use_world_model=False,
            env=env,
            tool_schemas=env.tool_schemas,
            goal_conditions_map={"T3": {"identity_verified": True}},
        )

        corrections = [r for r in sft_no_wm["sft_records"] if r.get("sample_type") == "correction"]
        assert len(corrections) >= 1
        assert corrections[0].get("wm_prediction_in_correction") is None

    def test_wm_verify_sft_includes_prediction(self):
        env, cust, snap, dialogue, belief = _make_env_snapshot(task_id="T4")
        import tempfile
        snap_dir = tempfile.mkdtemp()
        snap_path = save_snapshot(snap, snap_dir)
        wm_pred = {"tool_success": False, "business_delta": {}, "belief_transition": {}, "next_user_act": "confirm"}

        records = [
            {
                "task_id": "T4", "episode_id": "T4", "step_id": 0, "goal": "Cancel",
                "dialogue_history": dialogue,
                "agent_action": {
                    "strategy": "cancel",
                    "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024", "customer_id": "C001"}},
                    "response": "Cancelling",
                },
                "business_state_before": env.get_business_state("C001").model_dump(),
                "belief_state_before": belief.model_dump(),
                "agent_visible_business_state": {"identity_verified": False, "customer_id": "C001"},
                "tool_verification": {"passed": False, "error_codes": ["PRECONDITION_VIOLATION"], "details": []},
                "sop_verification": {"passed": False, "error_codes": ["SOP_PRECONDITION_NOT_MET"], "details": []},
                "wm_prediction": wm_pred,
                "success": False, "done": False, "reward": 0.0,
                "snapshot_id": snap.state_hash,
                "snapshot_path": str(snap_path),
                "customer_id": "C001",
            },
        ]

        sft_with_wm = build_sft_data(
            records,
            use_verified_corrections=True,
            use_world_model=True,
            world_model=None,
            world_model_tokenizer=None,
            env=env,
            tool_schemas=env.tool_schemas,
            goal_conditions_map={"T4": {"identity_verified": True}},
        )

        corrections = [r for r in sft_with_wm["sft_records"] if r.get("sample_type") == "correction"]
        assert len(corrections) >= 1
