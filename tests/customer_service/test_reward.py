from __future__ import annotations

import json
import pytest

from customer_service.reward import compute_reward
from customer_service.schemas import AgentAction, ToolCall, OutcomeVerificationResult


class TestComputeReward:
    def test_success(self):
        r = compute_reward(action=None, tool_success=None, tool_verification_passed=None, sop_verification_passed=None, outcome=None, done=True, success=True)
        assert r == 1.0

    def test_failure(self):
        r = compute_reward(action=None, tool_success=None, tool_verification_passed=None, sop_verification_passed=None, outcome=None, done=True, success=False)
        assert r == 0.0

    def test_tool_verification_fail(self):
        action = AgentAction(strategy="test", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C1"}), response="test")
        r = compute_reward(action=action, tool_success=None, tool_verification_passed=False, sop_verification_passed=None, outcome=None, done=False, success=False)
        assert r == 0.0

    def test_sop_violation(self):
        action = AgentAction(strategy="test", tool_call=ToolCall(name="cancel_order", arguments={"order_id": "A1"}), response="test")
        r = compute_reward(action=action, tool_success=True, tool_verification_passed=True, sop_verification_passed=False, outcome=None, done=False, success=False)
        assert r == 0.0

    def test_tool_success_bonus(self):
        action = AgentAction(strategy="test", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C1"}), response="test")
        r = compute_reward(action=action, tool_success=True, tool_verification_passed=True, sop_verification_passed=True, outcome=None, done=False, success=False)
        assert r == pytest.approx(0.1)

    def test_goal_progress_bonus(self):
        outcome = OutcomeVerificationResult(task_success=False, goal_progress=0.5, satisfied_conditions=["a"], remaining_conditions=["b"])
        action = AgentAction(strategy="test", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": "C1"}), response="test")
        r = compute_reward(action=action, tool_success=True, tool_verification_passed=True, sop_verification_passed=True, outcome=outcome, done=False, success=False)
        assert r == pytest.approx(0.2)

    def test_no_action_no_tool(self):
        r = compute_reward(action=None, tool_success=None, tool_verification_passed=None, sop_verification_passed=None, outcome=None, done=False, success=False)
        assert r == 0.0
