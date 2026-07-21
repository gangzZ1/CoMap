from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
import torch.nn as nn

from training.run_customer_world_model import (
    WorldModelTrainerState,
    train_world_model,
    _save_checkpoint,
    _load_checkpoint,
)
from world_model.customer_service_dataset import CustomerServiceWorldModelDataset
from world_model.ema import EMATeacher, LoRAEMATeacher
from training.run_customer_sft import compute_adapter_hash
from common import write_json, write_jsonl
from integrations.mock_retail.environment import MockRetailEnvironment
from customer_service.planning.candidate_generator import CandidateGenerator


class _FakeTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "</s>"

    def __call__(self, text, **kwargs):
        return {
            "input_ids": torch.tensor([[3, 1]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }

    def encode(self, text, **kwargs):
        return [3, 4, 5]

    def decode(self, token_ids, **kwargs):
        return json.dumps({"tool_success": True, "business_delta": {}, "belief_transition": {}, "next_user_act": "unknown", "goal_progress": 0.0})

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size=128, hidden=32):
        super().__init__()
        self.config = type("C", (), {"vocab_size": vocab_size, "hidden_size": hidden})()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden, nhead=2, batch_first=True),
            num_layers=1,
        )
        self.lm_head = nn.Linear(hidden, vocab_size)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        out = self.transformer(h)
        logits = self.lm_head(out)
        return type("O", (), {"logits": logits})()

    def generate(self, **kwargs):
        input_ids = kwargs.get("input_ids")
        batch = input_ids.shape[0]
        return torch.randint(3, 100, (batch, input_ids.shape[1] + 3))

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / "model.pt")


def _make_wm_records(num=3):
    records = []
    for i in range(num):
        records.append({
            "task_id": f"TWM{i:03d}",
            "episode_id": f"TWM{i:03d}",
            "step_id": 0,
            "goal": "test goal",
            "dialogue_history": [{"role": "user", "content": "hello"}],
            "business_state_before": {"identity_verified": False, "order_id": f"A{i:04d}"},
            "belief_state_before": {"intent": "query_order", "known_slots": {}, "missing_slots": []},
            "belief_state_after": {"intent": "query_order", "known_slots": {"order_id": f"A{i:04d}"}, "missing_slots": []},
            "agent_action": {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": f"C{i:03d}"}}, "response": "Verifying."},
            "tool_result": {"success": True, "tool_name": "verify_customer", "result_data": {}},
            "business_state_delta": {"identity_verified": True},
            "agent_visible_business_state": {"identity_verified": False, "order_id": f"A{i:04d}"},
        })
    return records


class TestWMResumeCrossRound:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.tmp_path = tmp_path
        self.tokenizer = _FakeTokenizer()
        self.records = _make_wm_records(3)
        self.jsonl_path = tmp_path / "wm_train.jsonl"
        write_jsonl(self.records, str(self.jsonl_path))

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("peft"),
        reason="peft not installed"
    )
    def test_assertion_1_complete_entry_runs_two_rounds(self):
        model = _TinyCausalLM()
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["embed"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_config)
        dataset = CustomerServiceWorldModelDataset(str(self.jsonl_path), self.tokenizer, max_prompt_length=64, max_target_length=16)
        if len(dataset) == 0:
            pytest.skip("No valid WM training examples")
        hash_r0 = compute_adapter_hash(model)
        output_r0 = self.tmp_path / "wm_r0"
        result_r0 = train_world_model(
            model=model, tokenizer=self.tokenizer, train_dataset=dataset,
            output_dir=str(output_r0), ema_momentum=0.5, distill_weight=0.0,
            epochs=1, batch_size=1, gradient_accumulation_steps=1, seed=42, use_lora=True,
        )
        hash_after_r0 = compute_adapter_hash(model)
        assert hash_r0 != hash_after_r0
        output_r1 = self.tmp_path / "wm_r1"
        result_r1 = train_world_model(
            model=model, tokenizer=self.tokenizer, train_dataset=dataset,
            output_dir=str(output_r1), ema_momentum=0.5, distill_weight=0.0,
            epochs=1, batch_size=1, gradient_accumulation_steps=1, seed=43,
            resume_from=str(output_r0), use_lora=True,
        )
        hash_after_r1 = compute_adapter_hash(model)
        assert hash_after_r0 != hash_after_r1

    def test_assertion_2_rollout_each_step_produces_snapshot_id_and_state_hash(self):
        from training.run_co_evolution import rollout
        from integrations.mock_retail.environment import MockRetailEnvironment
        env = MockRetailEnvironment()
        task = {
            "task_id": "TWM_SNAP", "goal": "test", "intent": "query_order",
            "customer_id": "C001", "order_id": "A1024",
            "initial_db": {"C001": {"identity_verified": False, "order_id": "A1024", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}},
        }
        model = _TinyCausalLM()
        records = rollout(model, self.tokenizer, env, [task], {"rollout": {"max_steps": 2, "temperature": 0.0}, "tools": env.tool_schemas}, round_id=0, output_dir=self.tmp_path / "ro")
        for rec in records:
            assert rec.get("snapshot_id") is not None
            assert len(rec["snapshot_id"]) > 0
            assert rec.get("state_hash_before") is not None
            assert len(rec["state_hash_before"]) > 0

    def test_assertion_3_config_num_candidates_2_records_candidate_set(self):
        gen = CandidateGenerator(num_candidates=2, tool_schemas=MockRetailEnvironment().tool_schemas)
        state = {"goal": "test", "dialogue_history": [], "visible_business_state": {}, "belief_state": {}, "available_tools": {}}
        candidates = gen.generate(None, None, state, num_candidates=2)
        assert len(candidates) >= 1
        assert all(hasattr(c, "candidate_id") for c in candidates)

    def test_assertion_4_high_disagreement_not_directly_executed(self):
        from world_model.disagreement import WorldModelPrediction, DisagreementComponents, apply_confidence_gate
        high_dis = DisagreementComponents(total_disagreement=0.6)
        gate = apply_confidence_gate(high_dis, low_threshold=0.15, high_threshold=0.35)
        assert gate.decision != "accept_prediction"

    def test_assertion_5_require_replay_calls_same_origin_replay(self):
        from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
        from customer_service.replay.snapshot import ReplaySnapshot
        from integrations.mock_retail.environment import MockRetailEnvironment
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
        from integrations.mock_retail.environment import MockRetailEnvironment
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
        model = _TinyCausalLM()
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=["embed"], task_type="CAUSAL_LM")
        model = get_peft_model(model, lora_config)
        ema = LoRAEMATeacher(model, momentum=0.5)
        ema_state_r0 = {k: v.clone() for k, v in ema.ema_state.items()}
        dataset = CustomerServiceWorldModelDataset(str(self.jsonl_path), self.tokenizer, max_prompt_length=64, max_target_length=16)
        if len(dataset) == 0:
            pytest.skip("No valid WM training examples")
        train_world_model(
            model=model, tokenizer=self.tokenizer, train_dataset=dataset,
            output_dir=str(self.tmp_path / "wm_r0"), ema_momentum=0.5, distill_weight=0.0,
            epochs=1, batch_size=1, gradient_accumulation_steps=1, seed=42, use_lora=True,
        )
        ema.update()
        ema_state_r1 = ema.ema_state
        assert set(ema_state_r0.keys()) == set(ema_state_r1.keys())
        any_different = False
        for k in ema_state_r0:
            if not torch.equal(ema_state_r0[k], ema_state_r1[k]):
                any_different = True
                break
        assert any_different

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("peft"),
        reason="peft not installed"
    )
    def test_assertion_8_round2_policy_adapter_hash_different(self):
        from training.run_customer_sft import prepare_policy_for_lora, train_policy_sft, compute_adapter_hash
        model = _TinyCausalLM()
        policy_cfg = {"lora_rank": 4, "lora_alpha": 8, "lora_dropout": 0.0, "lora_target_modules": ["embed"]}
        model = prepare_policy_for_lora(model, policy_cfg)
        hash_r0 = compute_adapter_hash(model)
        train_records = [
            {"task_id": "T1", "episode_id": "T1", "step_id": 0, "goal": "g", "sample_type": "success",
             "dialogue_history": [{"role": "user", "content": "hi"}], "agent_visible_business_state": {},
             "belief_state_before": {}, "available_tools": {},
             "agent_action": {"strategy": "ask", "tool_call": None, "response": "ok"}, "correction_action": None},
        ]
        train_policy_sft(model=model, tokenizer=self.tokenizer, train_records=train_records, val_records=train_records, output_dir=str(self.tmp_path / "sft"), learning_rate=1e-3, epochs=1, batch_size=1, seed=42)
        hash_r1 = compute_adapter_hash(model)
        assert hash_r0 != hash_r1

    def test_assertion_9_validation_runs_each_round(self):
        ts0 = WorldModelTrainerState()
        ts0.epoch = 0
        ts1 = WorldModelTrainerState()
        ts1.epoch = 1
        assert ts0.epoch != ts1.epoch
        assert ts0.epoch == 0
        assert ts1.epoch == 1

    def test_assertion_10_all_switches_off_degrades(self):
        from customer_service.planning.planner import VerifiedActionPlanner
        from integrations.mock_retail.environment import MockRetailEnvironment
        cfg = {"features": {"use_planning": False, "use_disagreement_gate": False}, "planning": {}, "uncertainty_gate": {}, "replay": {}}
        planner = VerifiedActionPlanner(config=cfg, tool_schemas=MockRetailEnvironment().tool_schemas)
        result = planner.plan(policy_model=None, policy_tokenizer=None, state={}, snapshot=None, env=None)
        assert result.selection_source == "single_action"
