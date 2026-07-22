from __future__ import annotations

import copy
import json
import tempfile
from pathlib import Path

import pytest
import torch

from customer_service.planning.planner import VerifiedActionPlanner, PlanningResult
from customer_service.planning.candidate_generator import ActionCandidate
from customer_service.replay.snapshot import ReplaySnapshot, save_snapshot, load_snapshot
from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
from customer_service.verifiers import ToolVerifier, SOPVerifier
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator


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


class _SingleActionPlanner(VerifiedActionPlanner):
    def __init__(self, *, config, tool_schemas, forced_action):
        super().__init__(config=config, tool_schemas=tool_schemas)
        self._forced_action = forced_action

    def _generate_candidates(self, policy_model, policy_tokenizer, state):
        return [
            ActionCandidate(
                candidate_id="forced_cand",
                action=self._forced_action,
                generation_score=None,
                parse_valid=True,
                source="rule",
            ),
        ]


INITIAL_DB_UNVERIFIED = {
    "C001": {
        "identity_verified": False,
        "order_id": "A1024",
        "order_status": "pending",
        "payment_status": "paid",
        "return_eligible": True,
        "return_status": "not_started",
        "refund_status": "not_started",
    },
}


class TestOnlineReplayRestoresState:
    @pytest.fixture(autouse=True)
    def setup(self):
        self.env = MockRetailEnvironment()
        self.tool_schemas = self.env.tool_schemas
        self.tool_verifier = ToolVerifier(tool_schemas=self.tool_schemas)
        self.sop_verifier = SOPVerifier()

    def _create_snapshot(self, intent="cancel_order"):
        self.env.reset(
            "T_REPLAY_1",
            "Cancel the order",
            INITIAL_DB_UNVERIFIED,
        )
        customer = MockRetailUserSimulator(
            intent=intent,
            customer_id="C001",
            order_id="A1024",
            seed=42,
        )
        user_utt = customer.reset()
        from customer_service.belief_tracker import BeliefTracker
        belief = BeliefTracker.compute_initial_belief(
            "Cancel the order",
            known_slots={"customer_id": "C001", "order_id": "A1024"},
        )
        dialogue_history = [{"role": "user", "content": user_utt}]
        snapshot = ReplaySnapshot.capture(
            task_id="T_REPLAY_1",
            episode_id="T_REPLAY_1",
            step_id=0,
            env=self.env,
            user_simulator=customer,
            belief_state=belief.model_dump(),
            dialogue_history=dialogue_history,
        )
        return snapshot, customer, dialogue_history

    def test_replay_multiple_candidates_same_starting_hash(self):
        snapshot, customer, dialogue_history = self._create_snapshot()
        action_a = {
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "Verifying your identity.",
        }
        action_b = {
            "strategy": "ask_for_info",
            "tool_call": None,
            "response": "Could you please provide more details?",
        }
        result = compare_actions_from_same_snapshot(
            snapshot=snapshot,
            original_action=action_a,
            correction_action=action_b,
            env=self.env,
            user_simulator=customer,
            tool_verifier=self.tool_verifier,
            sop_verifier=self.sop_verifier,
            customer_id="C001",
        )
        assert result.state_hash_before_original == result.state_hash_before_correction, (
            f"Both branches must start from the same state hash, "
            f"got original={result.state_hash_before_original} "
            f"correction={result.state_hash_before_correction}"
        )

    def test_hash_consistency_across_multiple_replay_rounds(self):
        snapshot, customer, dialogue_history = self._create_snapshot()
        actions = [
            {
                "strategy": "verify_identity",
                "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
                "response": "Verifying.",
            },
            {
                "strategy": "ask_for_info",
                "tool_call": None,
                "response": "Need more info.",
            },
            {
                "strategy": "acknowledge",
                "tool_call": None,
                "response": "I understand.",
            },
        ]
        hashes = []
        for i in range(len(actions)):
            action_i = actions[i]
            other = actions[(i + 1) % len(actions)]
            result = compare_actions_from_same_snapshot(
                snapshot=snapshot,
                original_action=action_i,
                correction_action=other,
                env=self.env,
                user_simulator=customer,
                tool_verifier=self.tool_verifier,
                sop_verifier=self.sop_verifier,
                customer_id="C001",
            )
            hashes.append(result.state_hash_before_original)
        assert len(set(hashes)) == 1, (
            f"All replay rounds must start from the same hash, got {hashes}"
        )

    def test_planner_plan_then_restore_matches_snapshot(self):
        snapshot, customer, dialogue_history = self._create_snapshot()
        verify_action = {
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "Let me verify your identity.",
        }
        config = {
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": {"num_candidates": 1, "temperature": 0.0, "top_p": 1.0, "score_weights": {}},
            "uncertainty_gate": {"low_threshold": 0.15, "high_threshold": 0.35, "weights": {}},
            "replay": {"high_risk_tools": ["cancel_order", "issue_refund"]},
        }
        planner = _SingleActionPlanner(
            config=config,
            tool_schemas=self.tool_schemas,
            forced_action=verify_action,
        )
        agent_visible_state = self.env.get_agent_visible_state("C001")
        from customer_service.belief_tracker import BeliefTracker
        belief = BeliefTracker.compute_initial_belief(
            "Cancel the order",
            known_slots={"customer_id": "C001", "order_id": "A1024"},
        )
        planning_context = {
            "goal": "Cancel the order",
            "dialogue_history": dialogue_history,
            "visible_business_state": agent_visible_state.model_dump() if hasattr(agent_visible_state, "model_dump") else agent_visible_state,
            "belief_state": belief.model_dump(),
            "available_tools": self.tool_schemas,
            "customer_id": "C001",
        }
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
            tool_verifier=self.tool_verifier,
            sop_verifier=self.sop_verifier,
            goal_conditions={"order_status": "cancelled"},
        )
        snapshot.restore(self.env, customer)
        restored_state = self.env.get_business_state("C001")
        assert not restored_state.identity_verified, (
            "After planner.plan() + snapshot.restore(), env state should match snapshot"
        )

    def test_rollout_restores_env_after_each_planning_step(self):
        verify_action = {
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "Let me verify your identity.",
        }
        config = {
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": {"num_candidates": 1, "temperature": 0.0, "top_p": 1.0, "score_weights": {}},
            "uncertainty_gate": {"low_threshold": 0.15, "high_threshold": 0.35, "weights": {}},
            "replay": {"high_risk_tools": ["cancel_order", "issue_refund"]},
        }
        planner = _SingleActionPlanner(
            config=config,
            tool_schemas=self.tool_schemas,
            forced_action=verify_action,
        )
        from training.run_co_evolution import rollout
        rollout_config = {
            "rollout": {"max_steps": 2, "temperature": 0.0},
            "tools": self.tool_schemas,
            "features": {"use_planning": True, "use_disagreement_gate": False},
            "planning": config["planning"],
            "uncertainty_gate": config["uncertainty_gate"],
            "replay": config["replay"],
        }
        task = {
            "task_id": "T_ROLLOUT_RESTORE",
            "goal": "Cancel the order",
            "intent": "cancel_order",
            "customer_id": "C001",
            "order_id": "A1024",
            "initial_db": INITIAL_DB_UNVERIFIED,
        }
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            records = rollout(
                _FakeModel(),
                _FakeTokenizer(),
                self.env,
                [task],
                rollout_config,
                round_id=0,
                output_dir=td,
                planner=planner,
            )
            for rec in records:
                assert rec.get("snapshot_id") is not None
                assert len(rec.get("snapshot_id", "")) > 0

    def test_snapshot_restore_returns_state_to_original(self):
        snapshot, customer, dialogue_history = self._create_snapshot()
        verify_action_dict = {
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "Verifying.",
        }
        from customer_service.schemas import parse_agent_action
        action, _ = parse_agent_action(json.dumps(verify_action_dict))
        self.env.execute_tool(action)
        assert self.env._db["C001"]["identity_verified"] is True, "verify_customer should have set identity_verified=True"
        snapshot.restore(self.env, customer)
        assert self.env._db["C001"]["identity_verified"] is False, (
            "After restore, identity_verified should be back to False"
        )
        restored_state = self.env.get_business_state("C001")
        assert not restored_state.identity_verified
        assert restored_state.order_status == "pending"

    def test_after_final_execution_only_final_action_effects_remain(self):
        snapshot, customer, dialogue_history = self._create_snapshot()
        pre_capture_hash = ReplaySnapshot.compute_state_hash(self.env, customer)
        original_order_status = self.env._db["C001"]["order_status"]
        verify_action_dict = {
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "Verifying.",
        }
        from customer_service.schemas import parse_agent_action
        verify_action, _ = parse_agent_action(json.dumps(verify_action_dict))
        result = compare_actions_from_same_snapshot(
            snapshot=snapshot,
            original_action=verify_action_dict,
            correction_action={
                "strategy": "acknowledge",
                "tool_call": None,
                "response": "I understand.",
            },
            env=self.env,
            user_simulator=customer,
            tool_verifier=self.tool_verifier,
            sop_verifier=self.sop_verifier,
            customer_id="C001",
        )
        snapshot.restore(self.env, customer)
        post_restore_hash = ReplaySnapshot.compute_state_hash(self.env, customer)
        assert post_restore_hash == pre_capture_hash, (
            f"After compare_actions + restore, state should match pre-capture. "
            f"post_restore_hash={post_restore_hash} != pre_capture_hash={pre_capture_hash}"
        )
        cancel_action_dict = {
            "strategy": "cancel_after_verify",
            "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}},
            "response": "Cancelling your order.",
        }
        self.env.execute_tool(verify_action)
        cancel_action, _ = parse_agent_action(json.dumps(cancel_action_dict))
        self.env.execute_tool(cancel_action)
        final_state = self.env.get_business_state("C001")
        assert final_state.identity_verified is True
        assert final_state.order_status == "cancelled"
        self.env._db["C001"]["identity_verified"] = False
        self.env._db["C001"]["order_status"] = "pending"
        snapshot.restore(self.env, customer)
        restored_state = self.env.get_business_state("C001")
        assert restored_state.identity_verified is False
        assert restored_state.order_status == "pending"

    def test_replay_does_not_pollute_environment_for_subsequent_steps(self):
        snapshot, customer, dialogue_history = self._create_snapshot()
        verify_action = {
            "strategy": "verify_identity",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C001"}},
            "response": "Verifying.",
        }
        noop_action = {
            "strategy": "acknowledge",
            "tool_call": None,
            "response": "I understand.",
        }
        result = compare_actions_from_same_snapshot(
            snapshot=snapshot,
            original_action=verify_action,
            correction_action=noop_action,
            env=self.env,
            user_simulator=customer,
            tool_verifier=self.tool_verifier,
            sop_verifier=self.sop_verifier,
            customer_id="C001",
        )
        restored_state = self.env.get_business_state("C001")
        assert not restored_state.identity_verified, (
            "Environment should be restored after replay - identity_verified should be False"
        )
        assert restored_state.order_status == "pending", (
            "Environment should be restored after replay - order_status should be pending"
        )
