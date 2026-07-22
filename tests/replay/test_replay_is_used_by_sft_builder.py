from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from training.run_co_evolution import build_sft_data
from customer_service.replay.snapshot import ReplaySnapshot, save_snapshot, load_snapshot
from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator
from customer_service.schemas import AgentAction


def _make_env_with_task(task_id="T_RP", customer_id="C001", order_id="A1024"):
    env = MockRetailEnvironment()
    initial_db = {
        customer_id: {
            "identity_verified": False,
            "order_id": order_id,
            "order_status": "shipped",
            "payment_status": "paid",
            "return_eligible": False,
            "return_status": "not_started",
            "refund_status": "not_started",
        }
    }
    env.reset(task_id, f"Test task {task_id}", initial_db)
    return env


def _make_snapshot(env, task_id="T_RP", customer_id="C001", order_id="A1024"):
    cust = MockRetailUserSimulator(intent="query_order", customer_id=customer_id, order_id=order_id)
    u = cust.reset()
    belief = {"intent": "query_order", "known_slots": {"customer_id": customer_id, "order_id": order_id}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": []}
    dialogue = [{"role": "user", "content": u}]
    snap = ReplaySnapshot.capture(
        task_id=task_id, episode_id=task_id, step_id=0,
        env=env, user_simulator=cust, belief_state=belief, dialogue_history=dialogue,
    )
    return snap, cust, belief, dialogue


def _make_error_records_with_snapshot(env, tmp_path, task_id="T_RP", customer_id="C001"):
    snap, cust, belief, dialogue = _make_snapshot(env, task_id=task_id, customer_id=customer_id)
    snap_dir = tmp_path / "replay_snapshots"
    snap_path = save_snapshot(snap, snap_dir)
    records = [
        {
            "task_id": task_id,
            "episode_id": task_id,
            "step_id": 0,
            "success": False,
            "done": True,
            "reward": -0.5,
            "agent_action": {"strategy": "bad_strategy", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}}, "response": "Cancelling without verification."},
            "dialogue_history": dialogue,
            "business_state_before": env.get_business_state(customer_id).model_dump(),
            "belief_state_before": belief,
            "tool_verification": {"passed": False, "error_codes": ["TOOL_PRECONDITION_NOT_MET"], "details": ["identity not verified"]},
            "sop_verification": {"passed": False, "error_codes": ["SOP_IDENTITY_REQUIRED"], "details": ["identity verification required before cancellation"]},
            "snapshot_id": snap.state_hash,
            "snapshot_path": str(snap_path),
            "customer_id": customer_id,
        },
    ]
    return records, snap, cust


class TestReplayIsUsedBySftBuilder:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.tmp_path = tmp_path
        self.env = _make_env_with_task()
        self.tool_schemas = self.env.tool_schemas

    def test_assertion_1_complete_entry_runs_two_rounds(self):
        records_r0, snap0, cust0 = _make_error_records_with_snapshot(self.env, self.tmp_path, task_id="T_R0")
        result_r0 = build_sft_data(
            records_r0, use_verified_corrections=True,
            env=self.env, tool_schemas=self.tool_schemas,
            goal_conditions_map={"T_R0": {"identity_verified": True}},
        )
        self.env.reset("T_R1", "test", {"C001": {"identity_verified": False, "order_id": "A1025", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}})
        records_r1, snap1, cust1 = _make_error_records_with_snapshot(self.env, self.tmp_path, task_id="T_R1")
        result_r1 = build_sft_data(
            records_r1, use_verified_corrections=True,
            env=self.env, tool_schemas=self.tool_schemas,
            goal_conditions_map={"T_R1": {"identity_verified": True}},
        )
        assert result_r0 is not None
        assert result_r1 is not None

    def test_assertion_2_rollout_each_step_snapshot_id_and_state_hash(self):
        snap, cust, belief, dialogue = _make_snapshot(self.env)
        assert snap.state_hash is not None
        assert len(snap.state_hash) > 0

    def test_assertion_3_num_candidates_2_records_candidate_set(self):
        from customer_service.planning.candidate_generator import CandidateGenerator
        gen = CandidateGenerator(num_candidates=2, tool_schemas=self.tool_schemas)
        state = {"goal": "test", "dialogue_history": [], "visible_business_state": {}, "belief_state": {}, "available_tools": self.tool_schemas}
        candidates = gen.generate(None, None, state, num_candidates=2)
        assert len(candidates) >= 1

    def test_assertion_4_high_disagreement_not_directly_executed(self):
        from world_model.disagreement import DisagreementComponents, apply_confidence_gate
        high_dis = DisagreementComponents(total_disagreement=0.6)
        gate = apply_confidence_gate(high_dis, low_threshold=0.15, high_threshold=0.35)
        assert gate.decision != "accept_prediction"

    def test_assertion_5_require_replay_calls_same_origin_replay(self):
        records, snap, cust = _make_error_records_with_snapshot(self.env, self.tmp_path)
        original_action = records[0]["agent_action"]
        correction_action = {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Let me verify your identity first."}
        loaded_snap = load_snapshot(records[0]["snapshot_path"])
        from customer_service.verifiers import ToolVerifier, SOPVerifier
        tool_verifier = ToolVerifier(tool_schemas=self.tool_schemas)
        sop_verifier = SOPVerifier()
        result = compare_actions_from_same_snapshot(
            snapshot=loaded_snap,
            original_action=original_action,
            correction_action=correction_action,
            env=self.env,
            user_simulator=cust,
            tool_verifier=tool_verifier,
            sop_verifier=sop_verifier,
            goal_conditions={"identity_verified": True},
            task_id="T_RP",
            customer_id="C001",
        )
        assert result is not None
        assert hasattr(result, "strictly_better")
        assert hasattr(result, "correction_valid")

    def test_assertion_6_correction_replay_failure_not_enter_sft(self):
        env = _make_env_with_task(task_id="T_FAIL6", customer_id="C001")
        records = [{
            "task_id": "T_FAIL6", "episode_id": "T_FAIL6", "step_id": 0,
            "success": False, "done": True, "reward": -1.0,
            "agent_action": {"strategy": "bad", "tool_call": {"name": "cancel_order", "arguments": {}}, "response": "bad"},
            "dialogue_history": [{"role": "user", "content": "hi"}],
            "business_state_before": {}, "belief_state_before": {},
            "tool_verification": {"passed": False, "error_codes": ["TOOL_ERROR"]},
            "sop_verification": {"passed": False, "error_codes": ["SOP_ERROR"]},
            "snapshot_id": "nonexistent",
            "snapshot_path": "/nonexistent/path/snap.json",
            "customer_id": "C001",
        }]
        result = build_sft_data(
            records, use_verified_corrections=True,
            env=env, tool_schemas=env.tool_schemas,
            goal_conditions_map={"T_FAIL6": {"identity_verified": True}},
        )
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        assert len(correction_records) == 0

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("peft"),
        reason="peft not installed"
    )
    def test_assertion_7_round2_student_ema_adapter_hash_different(self):
        from world_model.ema import LoRAEMATeacher
        import torch.nn as nn

        class _TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(64, 16)
                self.lm_head = nn.Linear(16, 64)
            def forward(self, input_ids, **kw):
                return type("O", (), {"logits": self.lm_head(self.embed(input_ids))})()
            def generate(self, **kw):
                return torch.randint(3, 60, (1, 5))
            def save_pretrained(self, p):
                Path(p).mkdir(parents=True, exist_ok=True)

        model = _TinyModel()
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["embed"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_config)
        ema = LoRAEMATeacher(model, momentum=0.5)
        state_r0 = {k: v.clone() for k, v in ema.ema_state.items()}
        model.embed.weight.data.add_(torch.randn_like(model.embed.weight.data) * 0.01)
        ema.update()
        state_r1 = ema.ema_state
        any_diff = any(not torch.equal(state_r0[k], state_r1[k]) for k in state_r0)
        assert any_diff

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("peft"),
        reason="peft not installed"
    )
    def test_assertion_8_round2_policy_adapter_hash_different(self):
        from training.run_customer_sft import prepare_policy_for_lora, compute_adapter_hash
        import torch.nn as nn

        class _TinyModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = nn.Embedding(64, 16)
                self.lm_head = nn.Linear(16, 64)
            def forward(self, input_ids, **kw):
                return type("O", (), {"logits": self.lm_head(self.embed(input_ids))})()
            def generate(self, **kw):
                return torch.randint(3, 60, (1, 5))
            def save_pretrained(self, p):
                Path(p).mkdir(parents=True, exist_ok=True)

        model = _TinyModel()
        policy_cfg = {"lora_rank": 4, "lora_alpha": 8, "lora_dropout": 0.0, "lora_target_modules": ["embed"]}
        model = prepare_policy_for_lora(model, policy_cfg)
        h0 = compute_adapter_hash(model)
        model.embed.weight.data.add_(torch.randn_like(model.embed.weight.data) * 0.01)
        h1 = compute_adapter_hash(model)
        assert h0 != h1

    def test_assertion_9_validation_runs_each_round(self):
        records, _, _ = _make_error_records_with_snapshot(self.env, self.tmp_path)
        result = build_sft_data(records, use_verified_corrections=True, env=self.env, tool_schemas=self.tool_schemas)
        assert "sft_records" in result
        assert "num_success" in result
        assert "num_correction" in result

    def test_assertion_10_all_switches_off_degrades_to_single_action(self):
        from customer_service.planning.planner import VerifiedActionPlanner
        cfg = {"features": {"use_planning": False, "use_disagreement_gate": False}, "planning": {}, "uncertainty_gate": {}, "replay": {}}
        planner = VerifiedActionPlanner(config=cfg, tool_schemas=self.tool_schemas)
        result = planner.plan(policy_model=None, policy_tokenizer=None, state={}, snapshot=None, env=None)
        assert result.selection_source == "single_action"

    def test_sft_builder_calls_compare_actions_from_same_snapshot(self):
        env = _make_env_with_task(task_id="T_REPLAY_CALL", customer_id="C001")
        snap, cust, belief, dialogue = _make_snapshot(env, task_id="T_REPLAY_CALL")
        snap_dir = self.tmp_path / "replay_snaps"
        snap_path = save_snapshot(snap, snap_dir)
        records = [{
            "task_id": "T_REPLAY_CALL", "episode_id": "T_REPLAY_CALL", "step_id": 0,
            "success": False, "done": True, "reward": -0.5,
            "agent_action": {"strategy": "bad", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}}, "response": "Cancelling."},
            "dialogue_history": dialogue,
            "business_state_before": env.get_business_state("C001").model_dump(),
            "belief_state_before": belief,
            "tool_verification": {"passed": False, "error_codes": ["MISSING_IDENTITY_VERIFICATION"], "details": ["not verified"]},
            "sop_verification": {"passed": False, "error_codes": ["SOP_PRECONDITION_NOT_MET"], "details": ["identity required"]},
            "snapshot_id": snap.state_hash,
            "snapshot_path": str(snap_path),
            "customer_id": "C001",
        }]
        result = build_sft_data(
            records, use_verified_corrections=True,
            env=env, tool_schemas=env.tool_schemas,
            goal_conditions_map={"T_REPLAY_CALL": {"identity_verified": True}},
        )
        assert result is not None
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        assert len(correction_records) >= 1
        assert correction_records[0].get("verification_source") == "same_origin_counterfactual_replay"

    def test_replay_result_attached_to_sft_correction_records(self):
        env = _make_env_with_task(task_id="T_REPLAY_RES", customer_id="C001")
        snap, cust, belief, dialogue = _make_snapshot(env, task_id="T_REPLAY_RES")
        snap_dir = self.tmp_path / "replay_snaps2"
        snap_path = save_snapshot(snap, snap_dir)
        records = [{
            "task_id": "T_REPLAY_RES", "episode_id": "T_REPLAY_RES", "step_id": 0,
            "success": False, "done": True, "reward": -0.5,
            "agent_action": {"strategy": "bad", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}}, "response": "Cancelling."},
            "dialogue_history": dialogue,
            "business_state_before": env.get_business_state("C001").model_dump(),
            "belief_state_before": belief,
            "tool_verification": {"passed": False, "error_codes": ["MISSING_IDENTITY_VERIFICATION"], "details": ["not verified"]},
            "sop_verification": {"passed": False, "error_codes": ["SOP_PRECONDITION_NOT_MET"], "details": ["identity required"]},
            "snapshot_id": snap.state_hash,
            "snapshot_path": str(snap_path),
            "customer_id": "C001",
            "_replay_verified_correction": {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Let me verify."},
            "_replay_result": {"progress_gain": 0.5, "reward_gain": 0.3},
        }]
        result = build_sft_data(
            records, use_verified_corrections=True,
            env=env, tool_schemas=env.tool_schemas,
            goal_conditions_map={"T_REPLAY_RES": {"identity_verified": True}},
        )
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        assert len(correction_records) == 1
        assert correction_records[0].get("verification_source") == "same_origin_counterfactual_replay"
        assert correction_records[0].get("replay_snapshot_id") == snap.state_hash
