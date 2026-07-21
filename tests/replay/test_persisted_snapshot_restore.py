from __future__ import annotations

import pytest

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


def test_persisted_snapshot_restore(env, user_sim, belief, tmp_path):
    snapshot = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[{"role": "user", "content": "Cancel my order"}],
    )
    original_hash = snapshot.state_hash

    snapshot_dir = tmp_path / "replay_snapshots"
    snapshot_path = save_snapshot(snapshot, snapshot_dir)
    assert snapshot_path.exists()

    loaded = load_snapshot(snapshot_path)
    assert loaded.state_hash == original_hash

    env._db["C001"]["order_status"] = "cancelled"
    env._step_count += 1

    restored_belief = loaded.restore(env, user_sim)

    assert env._db["C001"]["order_status"] == "pending"
    assert env._step_count == 0
    assert restored_belief == belief.model_dump()

    fresh_snapshot = ReplaySnapshot.capture(
        task_id="T001",
        episode_id="E001",
        step_id=0,
        env=env,
        user_simulator=user_sim,
        belief_state=belief.model_dump(),
        dialogue_history=[{"role": "user", "content": "Cancel my order"}],
    )
    assert fresh_snapshot.state_hash == original_hash
