from __future__ import annotations

import pytest

from customer_service.belief_tracker import BeliefTracker
from customer_service.schemas import BeliefState


class TestBeliefTracker:
    def setup_method(self):
        self.tracker = BeliefTracker(
            tool_schemas={
                "cancel_order": {"required": ["order_id"]},
            },
            sop_rules={
                "cancel_order": {"preconditions": {"identity_verified": True}},
            },
        )

    def test_compute_initial_belief_cancel(self):
        belief = BeliefTracker.compute_initial_belief("I want to cancel my order")
        assert belief.intent == "cancel_order"

    def test_compute_initial_belief_return(self):
        belief = BeliefTracker.compute_initial_belief("I need a refund for my order")
        assert belief.intent == "return_order"

    def test_compute_initial_belief_query(self):
        belief = BeliefTracker.compute_initial_belief("check the status of my order")
        assert belief.intent == "query_order"

    def test_compute_initial_belief_unknown(self):
        belief = BeliefTracker.compute_initial_belief("something else")
        assert belief.intent is None

    def test_update_with_tool_result(self):
        belief = BeliefState(intent="cancel_order", known_slots={"order_id": "A1024"})
        updated = self.tracker.update(
            belief,
            tool_result={"success": True, "result_data": {"identity_verified": True}},
        )
        assert updated.known_slots["identity_verified"] is True

    def test_update_with_user_acceptance(self):
        belief = BeliefState(commitment="unknown")
        updated = self.tracker.update(belief, user_utterance="yes, go ahead")
        assert updated.commitment == "accepted"

    def test_update_with_user_rejection(self):
        belief = BeliefState(commitment="unknown")
        updated = self.tracker.update(belief, user_utterance="no, cancel it")
        assert updated.commitment == "rejected"

    def test_commitment_stays_unknown(self):
        belief = BeliefState(commitment="unknown")
        updated = self.tracker.update(belief, user_utterance="I see")
        assert updated.commitment == "unknown"

    def test_missing_slots_computed(self):
        belief = BeliefState(intent="cancel_order", known_slots={"order_id": "A1024"})
        missing = self.tracker.compute_missing_slots("cancel_order", belief.known_slots)
        assert "identity_verified" in missing
