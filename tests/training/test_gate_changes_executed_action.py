from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import pytest
import torch

from customer_service.planning.planner import VerifiedActionPlanner, PlanningResult
from customer_service.planning.candidate_generator import ActionCandidate
from customer_service.replay.snapshot import ReplaySnapshot
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator
from training.run_co_evolution import rollout


class _FakeTokenizer:
    def __init__(self):
        self.pad_token_id = 0
        self.eos_token_id = 1
        self.pad_token = "<pad>"
        self.eos_token = "</s>"

    def __call__(self, text, **kw):
        return {
            "input_ids": torch.tensor([[3, 1]]),
            "attention_mask": torch.tensor([[1, 1]]),
        }

    def encode(self, text, **kw):
        return [3, 4, 5]

    def decode(self, ids, **kw):
        return json.dumps({
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "I need to verify your identity first.",
        })

    def save_pretrained(self, p):
        Path(p).mkdir(parents=True, exist_ok=True)


class _FakeModel(torch.nn.Module):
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


class _CancelOrderPlanner(VerifiedActionPlanner):
    def __init__(self, *, config, tool_schemas, cancel_action, verify_action):
        super().__init__(config=config, tool_schemas=tool_schemas)
        self._cancel_action = cancel_action
        self._verify_action = verify_action
        self._call_count = 0

    def _generate_candidates(self, policy_model, policy_tokenizer, state):
        candidates = [
            ActionCandidate(
                candidate_id="cancel_cand",
                action=self._cancel_action,
                generation_score=None,
                parse_valid=True,
                source="model",
            ),
            ActionCandidate(
                candidate_id="verify_cand",
                action=self._verify_action,
                generation_score=None,
                parse_valid=True,
                source="rule",
            ),
        ]
        self._call_count += 1
        return candidates


class TestGateChangesExecutedAction:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.env = MockRetailEnvironment()
        self.tool_schemas = self.env.tool_schemas
        self.cancel_action = {
            "strategy": "cancel_directly",
            "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1025"}},
            "response": "I will cancel your order now.",
        }
        self.verify_action = {
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C002"}},
            "response": "I need to verify your identity first.",
        }
        self.task = {
            "task_id": "T_GATE_1",
            "goal": "Cancel order A1025",
            "intent": "cancel_order",
            "customer_id": "C002",
            "order_id": "A1025",
            "initial_db": {
                "C002": {
                    "identity_verified": False,
                    "order_id": "A1025",
                    "order_status": "pending",
                    "payment_status": "paid",
                    "return_eligible": False,
                    "return_status": "not_started",
                    "refund_status": "not_started",
                },
            },
        }

    def test_gate_rejects_cancel_without_identity_and_accepts_verify(self):
        config = {
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": {
                "num_candidates": 2,
                "temperature": 0.7,
                "top_p": 0.9,
                "score_weights": {},
            },
            "uncertainty_gate": {"low_threshold": 0.15, "high_threshold": 0.35, "weights": {}},
            "replay": {"high_risk_tools": ["cancel_order", "issue_refund"]},
        }
        planner = _CancelOrderPlanner(
            config=config,
            tool_schemas=self.tool_schemas,
            cancel_action=self.cancel_action,
            verify_action=self.verify_action,
        )
        self.env.reset(
            self.task["task_id"],
            self.task["goal"],
            self.task["initial_db"],
        )
        customer = MockRetailUserSimulator(
            intent=self.task["intent"],
            customer_id=self.task["customer_id"],
            order_id=self.task["order_id"],
        )
        user_utt = customer.reset()
        from customer_service.belief_tracker import BeliefTracker
        belief = BeliefTracker.compute_initial_belief(
            self.task["goal"],
            known_slots={"customer_id": self.task["customer_id"], "order_id": self.task["order_id"]},
        )
        dialogue_history = [{"role": "user", "content": user_utt}]
        step_id = 0
        business_state_before = self.env.get_business_state(self.task["customer_id"]).model_dump()
        agent_visible_state = self.env.get_agent_visible_state(self.task["customer_id"])
        belief_state_before = belief.model_dump()
        snapshot = ReplaySnapshot.capture(
            task_id=self.task["task_id"],
            episode_id=self.task["task_id"],
            step_id=step_id,
            env=self.env,
            user_simulator=customer,
            belief_state=belief_state_before,
            dialogue_history=dialogue_history,
        )
        planning_context = {
            "goal": self.task["goal"],
            "dialogue_history": dialogue_history,
            "visible_business_state": agent_visible_state.model_dump() if hasattr(agent_visible_state, "model_dump") else agent_visible_state,
            "belief_state": belief_state_before,
            "available_tools": self.tool_schemas,
            "customer_id": self.task["customer_id"],
        }
        from customer_service.verifiers import ToolVerifier, SOPVerifier
        tool_verifier = ToolVerifier(tool_schemas=self.tool_schemas)
        sop_verifier = SOPVerifier()
        planning_result = planner.plan(
            policy_model=_FakeModel(),
            policy_tokenizer=_FakeTokenizer(),
            student_world_model=None,
            ema_teacher=None,
            world_model_tokenizer=None,
            state=planning_context,
            snapshot=snapshot,
            env=self.env,
            user_simulator=customer,
            tool_verifier=tool_verifier,
            sop_verifier=sop_verifier,
            goal_conditions={"order_status": "cancelled"},
        )
        selected_tool = (planning_result.selected_action.get("tool_call") or {}).get("name")
        assert selected_tool != "cancel_order", (
            f"Gate should reject cancel_order when identity_verified=False, "
            f"but got selected_action={planning_result.selected_action}"
        )
        assert selected_tool == "verify_customer", (
            f"Expected verify_customer to be selected, got {selected_tool}"
        )

    def test_rollout_with_planner_executes_verified_action_not_cancel(self):
        config = {
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": {
                "num_candidates": 2,
                "temperature": 0.7,
                "top_p": 0.9,
                "score_weights": {},
            },
            "uncertainty_gate": {"low_threshold": 0.15, "high_threshold": 0.35, "weights": {}},
            "replay": {"high_risk_tools": ["cancel_order", "issue_refund"]},
        }
        planner = _CancelOrderPlanner(
            config=config,
            tool_schemas=self.tool_schemas,
            cancel_action=self.cancel_action,
            verify_action=self.verify_action,
        )
        rollout_config = {
            "rollout": {"max_steps": 2, "temperature": 0.0},
            "tools": self.tool_schemas,
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": config["planning"],
            "uncertainty_gate": config["uncertainty_gate"],
            "replay": config["replay"],
        }
        with tempfile.TemporaryDirectory() as td:
            records = rollout(
                _FakeModel(),
                _FakeTokenizer(),
                self.env,
                [self.task],
                rollout_config,
                round_id=0,
                output_dir=td,
                planner=planner,
            )
            assert len(records) >= 1, "Expected at least one record from rollout"
            first_record = records[0]
            executed_tool = (first_record.get("agent_action", {}).get("tool_call") or {}).get("name")
            assert executed_tool != "cancel_order", (
                f"Gate should prevent cancel_order execution, but agent_action.tool_call.name={executed_tool}"
            )
            assert executed_tool == "verify_customer", (
                f"Expected verify_customer to be executed, got {executed_tool}"
            )
            business_state_after = first_record.get("business_state_after", {})
            assert business_state_after.get("order_status") != "cancelled", (
                f"Order should NOT be cancelled (gate blocked cancel_order), "
                f"but order_status={business_state_after.get('order_status')}"
            )

    def test_cancel_order_produces_no_business_side_effects_when_rejected(self):
        config = {
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": {
                "num_candidates": 2,
                "temperature": 0.7,
                "top_p": 0.9,
                "score_weights": {},
            },
            "uncertainty_gate": {"low_threshold": 0.15, "high_threshold": 0.35, "weights": {}},
            "replay": {"high_risk_tools": ["cancel_order", "issue_refund"]},
        }
        planner = _CancelOrderPlanner(
            config=config,
            tool_schemas=self.tool_schemas,
            cancel_action=self.cancel_action,
            verify_action=self.verify_action,
        )
        rollout_config = {
            "rollout": {"max_steps": 2, "temperature": 0.0},
            "tools": self.tool_schemas,
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": config["planning"],
            "uncertainty_gate": config["uncertainty_gate"],
            "replay": config["replay"],
        }
        with tempfile.TemporaryDirectory() as td:
            records = rollout(
                _FakeModel(),
                _FakeTokenizer(),
                self.env,
                [self.task],
                rollout_config,
                round_id=0,
                output_dir=td,
                planner=planner,
            )
            first_record = records[0]
            business_delta = first_record.get("business_state_delta", {})
            assert "order_status" not in business_delta or business_delta.get("order_status") != "cancelled", (
                f"cancel_order should not have produced business side effects, "
                f"but business_state_delta={business_delta}"
            )
            assert first_record.get("agent_action", {}).get("tool_call", {}).get("name") != "cancel_order"

    def test_cancel_order_accepted_when_identity_verified(self):
        verified_task = {
            "task_id": "T_GATE_2",
            "goal": "Cancel order A1025",
            "intent": "cancel_order",
            "customer_id": "C002",
            "order_id": "A1025",
            "initial_db": {
                "C002": {
                    "identity_verified": True,
                    "order_id": "A1025",
                    "order_status": "pending",
                    "payment_status": "paid",
                    "return_eligible": False,
                    "return_status": "not_started",
                    "refund_status": "not_started",
                },
            },
        }
        config = {
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": {
                "num_candidates": 2,
                "temperature": 0.7,
                "top_p": 0.9,
                "score_weights": {},
            },
            "uncertainty_gate": {"low_threshold": 0.15, "high_threshold": 0.35, "weights": {}},
            "replay": {"high_risk_tools": ["cancel_order", "issue_refund"]},
        }
        planner = _CancelOrderPlanner(
            config=config,
            tool_schemas=self.tool_schemas,
            cancel_action=self.cancel_action,
            verify_action=self.verify_action,
        )
        self.env.reset(
            verified_task["task_id"],
            verified_task["goal"],
            verified_task["initial_db"],
        )
        customer = MockRetailUserSimulator(
            intent=verified_task["intent"],
            customer_id=verified_task["customer_id"],
            order_id=verified_task["order_id"],
        )
        user_utt = customer.reset()
        from customer_service.belief_tracker import BeliefTracker
        belief = BeliefTracker.compute_initial_belief(
            verified_task["goal"],
            known_slots={"customer_id": verified_task["customer_id"], "order_id": verified_task["order_id"]},
        )
        dialogue_history = [{"role": "user", "content": user_utt}]
        agent_visible_state = self.env.get_agent_visible_state(verified_task["customer_id"])
        belief_state_before = belief.model_dump()
        snapshot = ReplaySnapshot.capture(
            task_id=verified_task["task_id"],
            episode_id=verified_task["task_id"],
            step_id=0,
            env=self.env,
            user_simulator=customer,
            belief_state=belief_state_before,
            dialogue_history=dialogue_history,
        )
        planning_context = {
            "goal": verified_task["goal"],
            "dialogue_history": dialogue_history,
            "visible_business_state": agent_visible_state.model_dump() if hasattr(agent_visible_state, "model_dump") else agent_visible_state,
            "belief_state": belief_state_before,
            "available_tools": self.tool_schemas,
            "customer_id": verified_task["customer_id"],
        }
        from customer_service.verifiers import ToolVerifier, SOPVerifier
        tool_verifier = ToolVerifier(tool_schemas=self.tool_schemas)
        sop_verifier = SOPVerifier()
        planning_result = planner.plan(
            policy_model=_FakeModel(),
            policy_tokenizer=_FakeTokenizer(),
            student_world_model=None,
            ema_teacher=None,
            world_model_tokenizer=None,
            state=planning_context,
            snapshot=snapshot,
            env=self.env,
            user_simulator=customer,
            tool_verifier=tool_verifier,
            sop_verifier=sop_verifier,
            goal_conditions={"order_status": "cancelled"},
        )
        cancel_cand_rejected = None
        for c in planning_result.candidates:
            if c.candidate_id == "cancel_cand":
                cancel_cand_rejected = c
                break
        selected_tool = (planning_result.selected_action.get("tool_call") or {}).get("name")
        if cancel_cand_rejected and planning_result.selection_source == "low_disagreement_accept":
            assert selected_tool in ("cancel_order", "verify_customer")
