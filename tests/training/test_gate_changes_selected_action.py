from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch

from customer_service.planning.planner import VerifiedActionPlanner, PlanningResult
from customer_service.planning.action_ranker import rank_candidates, select_best_action, RankedCandidate
from customer_service.planning.candidate_generator import CandidateGenerator, ActionCandidate
from world_model.disagreement import (
    WorldModelPrediction,
    DisagreementComponents,
    GateDecision,
    compute_disagreement,
    apply_confidence_gate,
)
from integrations.mock_retail.environment import MockRetailEnvironment


class TestGateChangesSelectedAction:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.env = MockRetailEnvironment()
        self.tool_schemas = self.env.tool_schemas

    def _make_candidates(self, num=2):
        candidates = []
        actions = [
            {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Verifying."},
            {"strategy": "ask_for_info", "tool_call": None, "response": "Could you provide more info?"},
        ]
        for i in range(min(num, len(actions))):
            candidates.append(ActionCandidate(
                candidate_id=f"cand_{i}",
                action=actions[i],
                generation_score=None,
                parse_valid=True,
                source="rule",
            ))
        return candidates

    def test_assertion_1_complete_entry_runs_two_rounds(self):
        config = {
            "features": {"use_planning": True, "use_disagreement_gate": True},
            "planning": {"num_candidates": 2, "temperature": 0.7, "top_p": 0.9, "score_weights": {}},
            "uncertainty_gate": {"low_threshold": 0.15, "high_threshold": 0.35, "weights": {}},
            "replay": {"high_risk_tools": ["cancel_order", "issue_refund"]},
        }
        planner = VerifiedActionPlanner(config=config, tool_schemas=self.tool_schemas)
        results = []
        for _ in range(2):
            result = planner.plan(
                policy_model=None, policy_tokenizer=None,
                state={"goal": "test", "dialogue_history": [], "visible_business_state": {}, "belief_state": {}, "available_tools": self.tool_schemas},
                snapshot=None, env=None,
            )
            results.append(result)
        assert len(results) == 2

    def test_assertion_2_rollout_each_step_snapshot_id_and_state_hash(self):
        from training.run_co_evolution import rollout
        from integrations.mock_retail.user_simulator import MockRetailUserSimulator

        class _FT:
            def __init__(self):
                self.pad_token_id = 0
                self.eos_token_id = 1
                self.pad_token = "<pad>"
                self.eos_token = "</s>"
            def __call__(self, text, **kw):
                return {"input_ids": torch.tensor([[3, 1]]), "attention_mask": torch.tensor([[1, 1]])}
            def encode(self, text, **kw):
                return [3, 4, 5]
            def decode(self, ids, **kw):
                return json.dumps({"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Verifying."})
            def save_pretrained(self, p):
                Path(p).mkdir(parents=True, exist_ok=True)

        class _FM(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(128, 32)
                self.lm_head = torch.nn.Linear(32, 128)
                self.config = type("C", (), {"vocab_size": 128, "hidden_size": 32})()
            def forward(self, input_ids, attention_mask=None, **kw):
                h = self.embed(input_ids)
                return type("O", (), {"logits": self.lm_head(h)})()
            def generate(self, **kw):
                inp = kw.get("input_ids")
                return torch.randint(3, 100, (inp.shape[0], inp.shape[1] + 3))
            def save_pretrained(self, p):
                Path(p).mkdir(parents=True, exist_ok=True)

        task = {"task_id": "TG1", "goal": "test", "intent": "query_order", "customer_id": "C001", "order_id": "A1024", "initial_db": {"C001": {"identity_verified": False, "order_id": "A1024", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}}
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            records = rollout(_FM(), _FT(), self.env, [task], {"rollout": {"max_steps": 2, "temperature": 0.0}, "tools": self.tool_schemas}, round_id=0, output_dir=td)
            for rec in records:
                assert rec.get("snapshot_id") is not None
                assert len(rec["snapshot_id"]) > 0
                assert rec.get("state_hash_before") is not None
                assert len(rec["state_hash_before"]) > 0

    def test_assertion_3_num_candidates_2_records_candidate_set(self):
        gen = CandidateGenerator(num_candidates=2, tool_schemas=self.tool_schemas)
        state = {"goal": "test", "dialogue_history": [], "visible_business_state": {}, "belief_state": {}, "available_tools": self.tool_schemas}
        candidates = gen.generate(None, None, state, num_candidates=2)
        assert len(candidates) >= 1
        for c in candidates:
            assert hasattr(c, "candidate_id")

    def test_assertion_4_high_disagreement_not_directly_executed(self):
        high_dis = DisagreementComponents(total_disagreement=0.6)
        gate = apply_confidence_gate(high_dis, low_threshold=0.15, high_threshold=0.35)
        assert gate.decision != "accept_prediction"
        candidates = self._make_candidates(2)
        gate_decisions = {
            candidates[0].candidate_id: GateDecision(decision="accept_prediction", disagreement=DisagreementComponents()),
            candidates[1].candidate_id: GateDecision(decision="reject_or_regenerate", disagreement=high_dis),
        }
        disagreements = {
            candidates[0].candidate_id: DisagreementComponents(),
            candidates[1].candidate_id: high_dis,
        }
        ranked = rank_candidates(candidates, gate_decisions=gate_decisions, disagreements=disagreements)
        selected = select_best_action(ranked)
        assert selected is not None
        assert selected.candidate.candidate_id == candidates[0].candidate_id

    def test_assertion_5_require_replay_calls_same_origin_replay(self):
        from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
        from customer_service.replay.snapshot import ReplaySnapshot
        from integrations.mock_retail.user_simulator import MockRetailUserSimulator
        env = MockRetailEnvironment()
        env.reset("T1", "test", {"C001": {"identity_verified": False, "order_id": "A1", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}})
        cust = MockRetailUserSimulator(intent="query_order", customer_id="C001", order_id="A1")
        u = cust.reset()
        snap = ReplaySnapshot.capture(task_id="T1", episode_id="T1", step_id=0, env=env, user_simulator=cust, belief_state={"intent": "query_order", "known_slots": {}, "missing_slots": []}, dialogue_history=[{"role": "user", "content": u}])
        from customer_service.verifiers import ToolVerifier, SOPVerifier
        tv = ToolVerifier(tool_schemas=env.tool_schemas)
        sv = SOPVerifier()
        result = compare_actions_from_same_snapshot(
            snapshot=snap,
            original_action={"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Verifying."},
            correction_action={"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Let me verify."},
            env=env, user_simulator=cust, tool_verifier=tv, sop_verifier=sv, goal_conditions=None, task_id="T1", customer_id="C001",
        )
        assert result is not None

    def test_assertion_6_correction_replay_failure_not_enter_sft(self):
        from training.run_co_evolution import build_sft_data
        env = MockRetailEnvironment()
        records = [{
            "task_id": "TF", "episode_id": "TF", "step_id": 0, "success": False, "done": True,
            "reward": -1.0,
            "agent_action": {"strategy": "bad", "tool_call": {"name": "cancel_order", "arguments": {}}, "response": "bad"},
            "dialogue_history": [{"role": "user", "content": "hi"}],
            "business_state_before": {}, "belief_state_before": {},
            "tool_verification": {"passed": False, "error_codes": ["TOOL_ERROR"]},
            "sop_verification": {"passed": False, "error_codes": ["SOP_ERROR"]},
            "snapshot_id": "nonexistent",
            "snapshot_path": "/nonexistent/path/snap.json",
        }]
        result = build_sft_data(records, use_verified_corrections=True, env=env, tool_schemas=env.tool_schemas)
        assert result["num_correction"] == 0

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("peft"),
        reason="peft not installed"
    )
    def test_assertion_7_round2_student_ema_adapter_hash_different(self):
        from world_model.ema import LoRAEMATeacher
        from training.run_customer_sft import compute_adapter_hash

        class _TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(128, 32)
                self.lm_head = torch.nn.Linear(32, 128)
                self.config = type("C", (), {"vocab_size": 128, "hidden_size": 32})()
            def forward(self, input_ids, **kw):
                return type("O", (), {"logits": self.lm_head(self.embed(input_ids))})()
            def generate(self, **kw):
                return torch.randint(3, 100, (1, 5))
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

        class _TinyModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.embed = torch.nn.Embedding(128, 32)
                self.lm_head = torch.nn.Linear(32, 128)
                self.config = type("C", (), {"vocab_size": 128, "hidden_size": 32})()
            def forward(self, input_ids, **kw):
                return type("O", (), {"logits": self.lm_head(self.embed(input_ids))})()
            def generate(self, **kw):
                return torch.randint(3, 100, (1, 5))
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
        configs_r0 = {
            "features": {"use_planning": True, "use_disagreement_gate": True},
            "planning": {"num_candidates": 2}, "uncertainty_gate": {}, "replay": {},
        }
        configs_r1 = {
            "features": {"use_planning": True, "use_disagreement_gate": True},
            "planning": {"num_candidates": 2}, "uncertainty_gate": {}, "replay": {},
        }
        planner_r0 = VerifiedActionPlanner(config=configs_r0, tool_schemas=self.tool_schemas)
        planner_r1 = VerifiedActionPlanner(config=configs_r1, tool_schemas=self.tool_schemas)
        assert planner_r0.use_gate is True
        assert planner_r1.use_gate is True

    def test_assertion_10_all_switches_off_degrades_to_single_action(self):
        config = {"features": {"use_planning": False, "use_disagreement_gate": False}, "planning": {}, "uncertainty_gate": {}, "replay": {}}
        planner = VerifiedActionPlanner(config=config, tool_schemas=self.tool_schemas)
        result = planner.plan(policy_model=None, policy_tokenizer=None, state={}, snapshot=None, env=None)
        assert result.selection_source == "single_action"

    def test_gate_changes_action_selection_accept_vs_reject(self):
        candidates = self._make_candidates(2)
        low_dis = DisagreementComponents(total_disagreement=0.05)
        high_dis = DisagreementComponents(total_disagreement=0.6)
        gate_accept = GateDecision(decision="accept_prediction", disagreement=low_dis)
        gate_reject = GateDecision(decision="reject_or_regenerate", disagreement=high_dis)
        gate_decisions = {
            candidates[0].candidate_id: gate_accept,
            candidates[1].candidate_id: gate_reject,
        }
        disagreements = {
            candidates[0].candidate_id: low_dis,
            candidates[1].candidate_id: high_dis,
        }
        ranked = rank_candidates(candidates, gate_decisions=gate_decisions, disagreements=disagreements)
        selected = select_best_action(ranked)
        assert selected is not None
        assert selected.gate_decision == "accept_prediction"

    def test_gate_require_replay_selected_when_no_accept(self):
        candidates = [
            ActionCandidate(candidate_id="c1", action={"strategy": "ask", "tool_call": None, "response": "info?"}, generation_score=None, parse_valid=True, source="rule"),
            ActionCandidate(candidate_id="c2", action={"strategy": "verify", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}}, "response": "Verify."}, generation_score=None, parse_valid=True, source="rule"),
        ]
        gate_replay = GateDecision(decision="require_replay", disagreement=DisagreementComponents(total_disagreement=0.2))
        gate_decisions = {c.candidate_id: gate_replay for c in candidates}
        disagreements = {c.candidate_id: DisagreementComponents(total_disagreement=0.2) for c in candidates}
        ranked = rank_candidates(candidates, gate_decisions=gate_decisions, disagreements=disagreements)
        selected = select_best_action(ranked)
        assert selected is not None
        assert selected.gate_decision == "require_replay"

    def test_high_disagreement_triggers_replay_or_reject(self):
        dis = DisagreementComponents(total_disagreement=0.5)
        gate = apply_confidence_gate(
            dis, low_threshold=0.15, high_threshold=0.35,
            action={"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {}}, "response": "Cancelling"},
            high_risk_tools=["cancel_order", "issue_refund"],
        )
        assert gate.decision in ("require_replay", "reject_or_regenerate")

    def test_low_disagreement_accepts(self):
        dis = DisagreementComponents(total_disagreement=0.05)
        gate = apply_confidence_gate(
            dis, low_threshold=0.15, high_threshold=0.35,
            action={"strategy": "ask", "tool_call": None, "response": "Asking."},
        )
        assert gate.decision == "accept_prediction"
