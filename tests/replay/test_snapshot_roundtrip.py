from __future__ import annotations

import copy
import json

import pytest

from customer_service.belief_tracker import BeliefTracker
from customer_service.replay.snapshot import (
    ReplaySnapshot,
    load_snapshot,
    save_snapshot,
)
from customer_service.schemas import BeliefState
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator


@pytest.fixture
def env() -> MockRetailEnvironment:
    env = MockRetailEnvironment()
    env.reset(
        task_id="T001",
        goal="Cancel the order",
        initial_db={
            "C001": {
                "identity_verified": False,
                "order_id": "A1024",
                "order_status": "pending",
                "payment_status": "paid",
                "return_eligible": True,
                "return_status": "not_started",
                "refund_status": None,
            },
        },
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
def belief() -> BeliefState:
    return BeliefState(
        intent="cancel_order",
        known_slots={"customer_id": "C001", "order_id": "A1024"},
        missing_slots=[],
        commitment="unknown",
        unresolved_issues=[],
        next_user_act=None,
    )


def test_snapshot_capture_and_restore(env, user_sim, belief):
    snapshot = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[],
    )
    original_hash = snapshot.state_hash

    env._db["C001"]["order_status"] = "cancelled"
    env._step_count += 1

    restored_belief = snapshot.restore(env, user_sim)

    assert env._db["C001"]["order_status"] == "pending"
    assert env._step_count == 0
    assert restored_belief == belief.model_dump()
    assert snapshot.state_hash == original_hash


def test_snapshot_deep_copy(env, user_sim, belief):
    snapshot = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[{"role": "user", "content": "hi"}],
    )

    snapshot.environment_state["db"]["C001"]["order_status"] = "cancelled"
    assert env._db["C001"]["order_status"] == "pending"

    snapshot.belief_state["intent"] = "query_order"
    assert belief.intent == "cancel_order"

    snapshot.dialogue_history.append({"role": "assistant", "content": "hello"})
    assert len(snapshot.dialogue_history) == 2

    env._db["C001"]["payment_status"] = "refunded"
    assert snapshot.environment_state["db"]["C001"]["payment_status"] == "paid"


def test_user_simulator_export_import(user_sim):
    user_sim.reset()
    user_sim.respond("Can you provide your customer id?", tool_result=None)

    exported = user_sim.export_state()
    original_turn_count = exported["turn_count"]

    user_sim.respond("What about your order id?", tool_result=None)

    assert user_sim._turn_count != original_turn_count

    user_sim.import_state(exported)

    assert user_sim._turn_count == original_turn_count
    assert user_sim._finished == exported["finished"]
    assert user_sim._satisfied == exported["satisfied"]


def test_snapshot_save_load_roundtrip(env, user_sim, belief, tmp_path):
    snapshot = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[{"role": "user", "content": "Cancel my order"}],
    )

    saved_path = save_snapshot(snapshot, str(tmp_path))
    assert saved_path.exists()

    loaded = load_snapshot(saved_path)

    assert loaded.task_id == snapshot.task_id
    assert loaded.episode_id == snapshot.episode_id
    assert loaded.step_id == snapshot.step_id
    assert loaded.environment_state == snapshot.environment_state
    def _normalize(obj):
        if isinstance(obj, tuple):
            return [_normalize(v) for v in obj]
        if isinstance(obj, list):
            return [_normalize(v) for v in obj]
        if isinstance(obj, dict):
            return {k: _normalize(v) for k, v in obj.items()}
        return obj

    assert _normalize(loaded.user_simulator_state) == _normalize(snapshot.user_simulator_state)
    assert loaded.belief_state == snapshot.belief_state
    assert loaded.dialogue_history == snapshot.dialogue_history
    assert loaded.state_hash == snapshot.state_hash


def test_snapshot_state_hash_deterministic(env, user_sim, belief):
    snap1 = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[],
    )
    snap2 = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[],
    )

    assert snap1._compute_hash() == snap2._compute_hash()


def test_snapshot_state_hash_changes_on_mutation(env, user_sim, belief):
    snap_before = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[],
    )

    env._db["C001"]["order_status"] = "cancelled"

    snap_after = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[],
    )

    assert snap_before.state_hash != snap_after.state_hash


def test_hidden_fields_not_in_belief_state(env):
    visible = env.get_visible_business_state("C001")
    assert "return_eligible" not in visible
