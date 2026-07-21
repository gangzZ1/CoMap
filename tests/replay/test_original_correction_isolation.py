from __future__ import annotations

import copy

import pytest

from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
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
    }
    return SOPVerifier(rules=rules)


def test_original_cancel_does_not_affect_correction_state(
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

    assert result.original.business_state_after.get("order_status") == "cancelled"
    assert result.correction.business_state_after.get("order_status") == "pending"

    snapshot.restore(env, user_sim)
    assert env._db["C001"]["order_status"] == "pending"


def test_correction_sees_original_db(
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

    assert result.original.business_state_before.get("order_status") == "pending"
    assert result.correction.business_state_before.get("order_status") == "pending"
    assert result.original.business_state_before == result.correction.business_state_before


def test_sequential_replays_independent(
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

    result1 = compare_actions_from_same_snapshot(
        snapshot,
        cancel_action,
        query_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        customer_id="C001",
    )

    result2 = compare_actions_from_same_snapshot(
        snapshot,
        query_action,
        cancel_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        customer_id="C001",
    )

    assert result1.original.business_state_after.get("order_status") == "cancelled"
    assert result1.correction.business_state_after.get("order_status") == "pending"

    assert result2.original.business_state_after.get("order_status") == "pending"
    assert result2.correction.business_state_after.get("order_status") == "cancelled"

    assert result1.original.business_state_before.get("order_status") == "pending"
    assert result2.original.business_state_before.get("order_status") == "pending"


def test_restore_after_replay(
    snapshot, env, user_sim, tool_verifier, sop_verifier,
):
    original_db = copy.deepcopy(env._db)
    original_step = env._step_count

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

    compare_actions_from_same_snapshot(
        snapshot,
        cancel_action,
        query_action,
        env,
        user_sim,
        tool_verifier,
        sop_verifier,
        customer_id="C001",
    )

    snapshot.restore(env, user_sim)

    assert env._db == original_db
    assert env._step_count == original_step
