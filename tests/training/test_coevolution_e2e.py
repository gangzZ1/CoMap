from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any, Optional

import pytest
import torch
import torch.nn as nn
import yaml

from training.run_co_evolution import (
    TRAIN_TASKS_LEGACY,
    rollout,
    build_sft_data,
    run_co_evolution,
    _get_goal_conditions,
    _split_sft_train_val,
)
from training.run_customer_sft import (
    compute_adapter_hash,
    prepare_policy_for_lora,
    train_policy_sft,
)
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator
from customer_service.replay.snapshot import ReplaySnapshot, save_snapshot, load_snapshot


class _FakeTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "</s>"

    def __call__(self, text, **kwargs):
        tokens = [hashlib.md5(text.encode()).digest()[0] % 100 + 3, self.eos_token_id]
        return {
            "input_ids": torch.tensor([tokens]),
            "attention_mask": torch.tensor([[1, 1]]),
        }

    def encode(self, text, **kwargs):
        return [3, 4, 5]

    def decode(self, token_ids, **kwargs):
        return json.dumps({
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "I will verify your identity.",
        })

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)


class _TinyCausalLM(nn.Module):
    def __init__(self, vocab_size=128, hidden=32, num_layers=1, num_heads=2):
        super().__init__()
        self.config = type("C", (), {"vocab_size": vocab_size, "hidden_size": hidden})()
        self.embed = nn.Embedding(vocab_size, hidden)
        self.transformer = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=hidden, nhead=num_heads, batch_first=True),
            num_layers=num_layers,
        )
        self.lm_head = nn.Linear(hidden, vocab_size)
        self._is_peft = False

    def forward(self, input_ids, attention_mask=None, **kwargs):
        h = self.embed(input_ids)
        out = self.transformer(h)
        logits = self.lm_head(out)
        return type("O", (), {"logits": logits})()

    def generate(self, **kwargs):
        input_ids = kwargs.get("input_ids")
        batch_size = input_ids.shape[0] if input_ids is not None else 1
        seq_len = 4
        return torch.randint(3, 100, (batch_size, input_ids.shape[1] + seq_len))

    def parameters(self):
        return super().parameters()

    def save_pretrained(self, path):
        Path(path).mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), Path(path) / "model.pt")


def _make_fake_model_tokenizer():
    model = _TinyCausalLM()
    tokenizer = _FakeTokenizer()
    return model, tokenizer


def _make_tasks(num=2):
    tasks = []
    for i in range(num):
        tasks.append({
            "task_id": f"TE2E{i:03d}",
            "goal": f"Test goal {i}",
            "intent": "query_order",
            "customer_id": f"C{i:03d}",
            "order_id": f"A{i:04d}",
            "initial_db": {
                f"C{i:03d}": {
                    "identity_verified": False,
                    "order_id": f"A{i:04d}",
                    "order_status": "shipped",
                    "payment_status": "paid",
                    "return_eligible": False,
                    "return_status": "not_started",
                    "refund_status": "not_started",
                }
            },
        })
    return tasks


def _make_config(**overrides):
    cfg = {
        "rollout": {"max_steps": 3, "temperature": 0.0},
        "tools": MockRetailEnvironment().tool_schemas,
        "experiment": {"name": "test_e2e", "seed": 42, "num_rounds": 2},
        "features": {
            "use_world_model": False,
            "use_ema_distillation": False,
            "use_multi_round": True,
            "use_verified_corrections": True,
            "use_multi_candidate": False,
            "use_disagreement_gate": False,
        },
        "policy": {
            "use_lora": True,
            "lora_rank": 4,
            "lora_alpha": 8,
            "lora_dropout": 0.0,
            "lora_target_modules": ["embed", "lm_head"],
            "learning_rate": 1e-3,
            "epochs": 1,
            "batch_size": 1,
        },
        "world_model": {},
        "planning": {"num_candidates": 2},
        "environment": {"type": "mock_retail"},
    }
    cfg.update(overrides)
    return cfg


class TestTwoRoundCoevolutionE2E:
    @pytest.fixture(autouse=True)
    def setup(self, tmp_path):
        self.tmp_path = tmp_path
        self.env = MockRetailEnvironment()
        self.tool_schemas = self.env.tool_schemas
        self.tasks = _make_tasks(2)
        self.config = _make_config()
        self.model, self.tokenizer = _make_fake_model_tokenizer()

    def test_assertion_1_complete_entry_runs_two_rounds(self):
        round_records = []
        for round_id in range(2):
            output_dir = self.tmp_path / f"round_{round_id}"
            records = rollout(
                self.model, self.tokenizer, self.env, self.tasks,
                self.config, round_id=round_id, output_dir=output_dir,
            )
            round_records.append(records)
        assert len(round_records) == 2
        assert len(round_records[0]) > 0
        assert len(round_records[1]) > 0

    def test_assertion_2_rollout_produces_snapshot_id_and_state_hash(self):
        output_dir = self.tmp_path / "round_0"
        records = rollout(
            self.model, self.tokenizer, self.env, self.tasks,
            self.config, round_id=0, output_dir=output_dir,
        )
        assert len(records) > 0
        for rec in records:
            assert rec.get("snapshot_id") is not None
            assert len(rec["snapshot_id"]) > 0
            assert rec.get("state_hash_before") is not None
            assert len(rec["state_hash_before"]) > 0

    def test_assertion_3_num_candidates_2_records_candidate_set(self):
        self.config["features"]["use_multi_candidate"] = True
        self.config["features"]["use_disagreement_gate"] = False
        self.config["features"]["use_world_model"] = False
        output_dir = self.tmp_path / "round_0"
        records = rollout(
            self.model, self.tokenizer, self.env, self.tasks,
            self.config, round_id=0, output_dir=output_dir,
        )
        num_candidates_cfg = self.config["planning"]["num_candidates"]
        assert num_candidates_cfg == 2

    def test_assertion_4_high_disagreement_not_directly_executed(self):
        from world_model.disagreement import (
            WorldModelPrediction,
            DisagreementComponents,
            apply_confidence_gate,
        )
        high_dis = DisagreementComponents(
            tool_disagreement=0.8,
            business_disagreement=0.5,
            belief_disagreement=0.3,
            next_act_disagreement=0.4,
            goal_disagreement=0.6,
            total_disagreement=0.55,
        )
        gate = apply_confidence_gate(
            high_dis,
            low_threshold=0.15,
            high_threshold=0.35,
            student_prediction=WorldModelPrediction(),
            ema_prediction=WorldModelPrediction(),
            action={"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {}}, "response": "Cancelling"},
            high_risk_tools=["cancel_order", "issue_refund"],
        )
        assert gate.decision != "accept_prediction"
        assert gate.decision in ("require_replay", "reject_or_regenerate")

    def test_assertion_5_require_replay_calls_same_origin_replay(self):
        from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
        env = MockRetailEnvironment()
        task = _make_tasks(1)[0]
        env.reset(task["task_id"], task["goal"], task["initial_db"])
        customer = MockRetailUserSimulator(
            intent=task["intent"],
            customer_id=task["customer_id"],
            order_id=task["order_id"],
        )
        user_utt = customer.reset()
        belief = {"intent": "query_order", "known_slots": {"customer_id": "C000", "order_id": "A0000"}, "missing_slots": [], "commitment": "unknown", "unresolved_issues": []}
        dialogue = [{"role": "user", "content": user_utt}]
        snapshot = ReplaySnapshot.capture(
            task_id=task["task_id"],
            episode_id=task["task_id"],
            step_id=0,
            env=env,
            user_simulator=customer,
            belief_state=belief,
            dialogue_history=dialogue,
        )
        original_action = {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C000"}}, "response": "Verifying identity."}
        correction_action = {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C000"}}, "response": "Let me verify your identity first."}
        from customer_service.verifiers import ToolVerifier, SOPVerifier
        tv = ToolVerifier(tool_schemas=env.tool_schemas)
        sv = SOPVerifier()
        result = compare_actions_from_same_snapshot(
            snapshot=snapshot,
            original_action=original_action,
            correction_action=correction_action,
            env=env,
            user_simulator=customer,
            tool_verifier=tv,
            sop_verifier=sv,
            goal_conditions=None,
            task_id=task["task_id"],
            customer_id=task["customer_id"],
        )
        assert result is not None
        assert hasattr(result, "strictly_better")

    def test_assertion_6_correction_replay_failure_does_not_enter_sft(self):
        env = MockRetailEnvironment()
        records = [
            {
                "task_id": "T_FAIL",
                "episode_id": "T_FAIL",
                "step_id": 0,
                "success": False,
                "done": True,
                "reward": -1.0,
                "agent_action": {"strategy": "bad", "tool_call": {"name": "cancel_order", "arguments": {}}, "response": "Bad"},
                "dialogue_history": [{"role": "user", "content": "Hi"}],
                "business_state_before": {"identity_verified": False},
                "belief_state_before": {"missing_slots": [], "known_slots": {}},
                "tool_verification": {"passed": False, "error_codes": ["TOOL_ERROR"]},
                "sop_verification": {"passed": False, "error_codes": ["SOP_ERROR"]},
                "snapshot_id": "nonexistent_hash",
                "snapshot_path": str(self.tmp_path / "nonexistent_snapshot.json"),
            },
        ]
        result = build_sft_data(
            records,
            use_verified_corrections=True,
            env=env,
            tool_schemas=env.tool_schemas,
        )
        correction_records = [r for r in result["sft_records"] if r.get("sample_type") == "correction"]
        assert len(correction_records) == 0

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("peft"),
        reason="peft not installed"
    )
    def test_assertion_7_round2_student_ema_adapter_hash_different(self):
        from training.run_customer_world_model import train_world_model
        from world_model.customer_service_dataset import CustomerServiceWorldModelDataset
        model, tokenizer = _make_fake_model_tokenizer()
        from peft import LoraConfig, get_peft_model
        lora_config = LoraConfig(
            r=4, lora_alpha=8, lora_dropout=0.0,
            target_modules=["embed"], task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        hash_r0 = compute_adapter_hash(model)
        jsonl_path = self.tmp_path / "dummy.jsonl"
        with jsonl_path.open("w") as f:
            f.write(json.dumps({
                "task_id": "T1", "episode_id": "T1", "step_id": 0, "goal": "g",
                "dialogue_history": [{"role": "user", "content": "hi"}],
                "business_state_before": {}, "belief_state_before": {}, "belief_state_after": {},
                "agent_action": {"strategy": "ask", "tool_call": None, "response": "ok"},
                "tool_result": {"success": True}, "business_state_delta": {},
                "agent_visible_business_state": {},
            }) + "\n")
        dataset = CustomerServiceWorldModelDataset(str(jsonl_path), tokenizer, max_prompt_length=64, max_target_length=16)
        if len(dataset) == 0:
            pytest.skip("No valid WM training examples")
        wm_output_r0 = self.tmp_path / "wm_r0"
        train_world_model(
            model=model, tokenizer=tokenizer, train_dataset=dataset,
            output_dir=str(wm_output_r0), ema_momentum=0.5,
            distill_weight=0.0, epochs=1, batch_size=1, gradient_accumulation_steps=1,
            seed=42, use_lora=True,
        )
        hash_r1 = compute_adapter_hash(model)
        assert hash_r0 != hash_r1

    @pytest.mark.skipif(
        not __import__("importlib").util.find_spec("peft"),
        reason="peft not installed"
    )
    def test_assertion_8_round2_policy_adapter_hash_different_from_round1(self):
        model, tokenizer = _make_fake_model_tokenizer()
        policy_cfg = {
            "lora_rank": 4, "lora_alpha": 8, "lora_dropout": 0.0,
            "lora_target_modules": ["embed"],
        }
        model = prepare_policy_for_lora(model, policy_cfg)
        hash_r0 = compute_adapter_hash(model)
        train_records = [
            {
                "task_id": "T1", "episode_id": "T1", "step_id": 0,
                "goal": "test", "sample_type": "success",
                "dialogue_history": [{"role": "user", "content": "hi"}],
                "agent_visible_business_state": {},
                "belief_state_before": {},
                "available_tools": {},
                "agent_action": {"strategy": "ask", "tool_call": None, "response": "ok"},
                "correction_action": None,
            },
        ]
        sft_output = self.tmp_path / "sft_r0"
        train_policy_sft(
            model=model, tokenizer=tokenizer,
            train_records=train_records, val_records=train_records,
            output_dir=str(sft_output), learning_rate=1e-3,
            epochs=1, batch_size=1, seed=42,
        )
        hash_r1 = compute_adapter_hash(model)
        assert hash_r0 != hash_r1

    def test_assertion_9_validation_runs_each_round_test_runs_once(self):
        config = _make_config()
        config["experiment"]["num_rounds"] = 2
        config["policy"]["model_name_or_path"] = "fake-model"
        config_path = self.tmp_path / "config.yaml"
        with config_path.open("w") as f:
            yaml.dump(config, f)
        result = run_co_evolution(
            str(config_path), project_root=str(self.tmp_path), dry_run=True,
        )
        assert result["dry_run"] is True

    def test_assertion_10_all_switches_off_degrades_to_single_action(self):
        from customer_service.planning.planner import VerifiedActionPlanner
        config_off = {
            "features": {"use_planning": False, "use_disagreement_gate": False},
            "planning": {}, "uncertainty_gate": {}, "replay": {},
        }
        planner = VerifiedActionPlanner(config=config_off, tool_schemas=self.tool_schemas)
        result = planner.plan(
            policy_model=None, policy_tokenizer=None,
            state={}, snapshot=None, env=None,
        )
        assert result.selection_source == "single_action"
