from __future__ import annotations

import copy
import json

import pytest

from customer_service.belief_tracker import BeliefTracker
from customer_service.replay.counterfactual_replay import (
    compare_actions_from_same_snapshot,
    CounterfactualReplayResult,
    ReplayBranchResult,
)
from customer_service.replay.snapshot import ReplaySnapshot
from customer_service.schemas import BeliefState
from customer_service.verifiers import ToolVerifier, SOPVerifier
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator


@pytest.fixture
def initial_db():
    return {
        "C001": {
            "identity_verified": True,
            "order_id": "A1024",
            "order_status": "pending",
            "payment_status": "paid",
            "return_eligible": True,
            "return_status": "not_started",
            "refund_status": None,
        },
    }


@pytest.fixture
def env(initial_db) -> MockRetailEnvironment:
    env = MockRetailEnvironment()
    env.reset(
        task_id="T001",
        goal="Cancel the order for C001",
        initial_db=initial_db,
    )
    return env


@pytest.fixture
def user_sim() -> MockRetailUserSimulator:
    return MockRetailUserSimulator(
        intent="cancel_order",
        customer_id="C001",
        order_id="A1024",
        seed=42,
    )


@pytest.fixture
def belief() -> dict:
    return BeliefState(
        intent="cancel_order",
        known_slots={"customer_id": "C001", "order_id": "A1024"},
        missing_slots=[],
        commitment="unknown",
        unresolved_issues=[],
        next_user_act=None,
    ).model_dump()


@pytest.fixture
def dialogue_history() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "I want to cancel my order A1024"},
        {"role": "assistant", "content": "I can help you cancel that order."},
    ]


@pytest.fixture
def snapshot(env, user_sim, belief, dialogue_history) -> ReplaySnapshot:
    return ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief,
        dialogue_history=dialogue_history,
    )


@pytest.fixture
def tool_verifier(env) -> ToolVerifier:
    return ToolVerifier(tool_schemas=env.tool_schemas)


@pytest.fixture
def sop_verifier() -> SOPVerifier:
    rules = {
        "cancel_order": {
            "preconditions": {
                "identity_verified": True,
                "order_status": {"in": ["pending", "processing"]},
            },
        },
        "issue_refund": {
            "preconditions": {
                "identity_verified": True,
            },
            "required_before": ["check_return_eligibility"],
        },
    }
    return SOPVerifier(rules=rules)


def test_both_branches_same_origin_hash(
    snapshot, env, user_sim, tool_verifier, sop_verifier,
):
    original_action = {
        "strategy": "query_then_cancel",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "A1024"}},
        "response": "Let me look up your order first.",
    }
    correction_action = {
        "strategy": "direct_cancel",
        "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}},
        "response": "I will cancel your order now.",
    }

    result = compare_actions_from_same_snapshot(
        snapshot,
        original_action,
        correction_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        customer_id="C001",
    )

    assert isinstance(result, CounterfactualReplayResult)
    assert isinstance(result.original, ReplayBranchResult)
    assert isinstance(result.correction, ReplayBranchResult)
    assert result.original.state_hash_after != ""
    assert result.correction.state_hash_after != ""
    env_state = snapshot.environment_state
    assert snapshot.state_hash != ""
    both_from_same = (
        result.original.business_state_before["customer_id"]
        == result.correction.business_state_before["customer_id"]
    )
    assert both_from_same


def test_original_branch_no_pollution(
    snapshot, env, user_sim, tool_verifier, sop_verifier,
):
    cancel_action = {
        "strategy": "cancel",
        "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}},
        "response": "Cancelling your order.",
    }
    query_action = {
        "strategy": "query",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "A1024"}},
        "response": "Let me check your order.",
    }

    result = compare_actions_from_same_snapshot(
        snapshot,
        cancel_action,
        query_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        customer_id="C001",
    )

    assert result.original.tool_result.get("success") is True
    assert result.correction.tool_result.get("success") is True
    assert result.original.business_state_after.get("order_status") == "cancelled"
    assert result.correction.business_state_after.get("order_status") == "pending"


def test_replay_failed_correction_rejected(
    snapshot, env, user_sim, tool_verifier, sop_verifier,
):
    original_action = {
        "strategy": "query",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "A1024"}},
        "response": "Looking up your order.",
    }
    bad_correction = {
        "strategy": "cancel_wrong_params",
        "tool_call": {"name": "cancel_order", "arguments": {}},
        "response": "I will cancel it.",
    }

    result = compare_actions_from_same_snapshot(
        snapshot,
        original_action,
        bad_correction,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        customer_id="C001",
    )

    assert result.correction_valid is False
    assert "tool_verification_failed" in result.rejection_reasons


def test_replay_no_improvement_rejected(
    snapshot, env, user_sim, tool_verifier, sop_verifier,
):
    query_a = {
        "strategy": "query_v1",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "A1024"}},
        "response": "Checking your order.",
    }
    query_b = {
        "strategy": "query_v2",
        "tool_call": {"name": "query_order", "arguments": {"order_id": "A1024"}},
        "response": "Let me look up your order details.",
    }

    result = compare_actions_from_same_snapshot(
        snapshot,
        query_a,
        query_b,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        customer_id="C001",
        require_strict_improvement=True,
    )

    assert result.correction_valid is False
    assert "insufficient_reward_gain" in result.rejection_reasons


def test_replay_strictly_better_accepted(
    snapshot, env, user_sim, tool_verifier, sop_verifier, belief,
):
    original_action = {
        "strategy": "just_talk",
        "tool_call": None,
        "response": "I understand you want to cancel.",
    }
    correction_action = {
        "strategy": "cancel_directly",
        "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}},
        "response": "I am cancelling your order now.",
    }
    goal_conditions = {
        "order_status": "cancelled",
    }

    result = compare_actions_from_same_snapshot(
        snapshot,
        original_action,
        correction_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        goal_conditions=goal_conditions,
        task_id="T001",
        customer_id="C001",
    )

    assert result.correction_valid is True
    assert result.strictly_better is True
    assert result.progress_gain > 0
    assert result.reward_gain > 0


def test_high_risk_tool_requires_strict_improvement(
    snapshot, env, user_sim, tool_verifier, sop_verifier,
):
    env._db["C001"]["order_status"] = "pending"
    env._db["C001"]["return_status"] = "approved"

    original_action = {
        "strategy": "cancel",
        "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}},
        "response": "Cancelling your order.",
    }
    refund_action = {
        "strategy": "refund_instead",
        "tool_call": {"name": "issue_refund", "arguments": {"order_id": "A1024", "amount": 99.0}},
        "response": "Issuing a refund.",
    }
    goal_conditions = {
        "order_status": "cancelled",
    }

    result = compare_actions_from_same_snapshot(
        snapshot,
        original_action,
        refund_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        goal_conditions=goal_conditions,
        task_id="T001",
        customer_id="C001",
    )

    if result.strictly_better:
        assert result.correction_valid is True
    else:
        assert "high_risk_tool_without_strict_improvement" in result.rejection_reasons


def test_progress_gain_computed(
    snapshot, env, user_sim, tool_verifier, sop_verifier,
):
    no_tool_action = {
        "strategy": "acknowledge",
        "tool_call": None,
        "response": "I understand your concern.",
    }
    cancel_action = {
        "strategy": "cancel",
        "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1024"}},
        "response": "Cancelling now.",
    }
    goal_conditions = {
        "order_status": "cancelled",
    }

    result = compare_actions_from_same_snapshot(
        snapshot,
        no_tool_action,
        cancel_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        goal_conditions=goal_conditions,
        task_id="T001",
        customer_id="C001",
    )

    assert result.progress_gain == pytest.approx(
        result.correction.goal_progress - result.original.goal_progress
    )
    assert result.reward_gain == pytest.approx(
        result.correction.reward - result.original.reward
    )
