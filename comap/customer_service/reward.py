from __future__ import annotations

from typing import Any

from .schemas import AgentAction, OutcomeVerificationResult


def compute_reward(
    *,
    action: AgentAction | None,
    tool_success: bool | None,
    tool_verification_passed: bool | None,
    sop_verification_passed: bool | None,
    outcome: OutcomeVerificationResult | None,
    done: bool,
    success: bool,
) -> float:
    if done and success:
        return 1.0
    if done and not success:
        return 0.0

    reward = 0.0
    if action is not None and action.tool_call is not None:
        if tool_verification_passed is False:
            reward -= 0.3
        elif sop_verification_passed is False:
            reward -= 0.2
        elif tool_success is False:
            reward -= 0.1
        elif tool_success is True:
            reward += 0.1

    if outcome is not None:
        reward += 0.2 * outcome.goal_progress

    return max(0.0, min(1.0, reward))
