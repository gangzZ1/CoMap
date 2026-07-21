from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from customer_service.schemas import (
    AgentAction,
    BusinessState,
    parse_agent_action,
    OutcomeVerificationResult,
)
from customer_service.state_delta import compute_business_delta
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier


@dataclass
class ReplayBranchResult:
    action: dict[str, Any]
    tool_result: dict[str, Any]
    business_state_before: dict[str, Any]
    business_state_after: dict[str, Any]
    business_delta: dict[str, Any]
    belief_state_after: dict[str, Any]
    next_user_act: Optional[str]
    tool_verification: dict[str, Any]
    sop_verification: dict[str, Any]
    outcome_verification: dict[str, Any]
    goal_progress: float
    side_effects: list[str]
    reward: float
    state_hash_after: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CounterfactualReplayResult:
    original: ReplayBranchResult
    correction: ReplayBranchResult
    correction_valid: bool
    strictly_better: bool
    progress_gain: float
    reward_gain: float
    risk_delta: float
    rejection_reasons: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _execute_complete_turn(
    action_dict: dict[str, Any],
    env,
    user_simulator,
    belief_state: dict[str, Any],
    dialogue_history: list[dict[str, str]],
    tool_verifier: ToolVerifier,
    sop_verifier: SOPVerifier,
    goal_conditions: Optional[dict[str, Any]],
    task_id: str,
    customer_id: str,
) -> ReplayBranchResult:
    action, parse_error = parse_agent_action(json.dumps(action_dict))
    if parse_error:
        return ReplayBranchResult(
            action=action_dict,
            tool_result={"success": False, "error_message": parse_error},
            business_state_before=copy.deepcopy(env.get_visible_business_state(customer_id)),
            business_state_after=copy.deepcopy(env.get_visible_business_state(customer_id)),
            business_delta={},
            belief_state_after=copy.deepcopy(belief_state),
            next_user_act=None,
            tool_verification={"passed": False, "error_codes": ["ACTION_PARSE_ERROR"], "details": [parse_error]},
            sop_verification={"passed": False, "error_codes": ["ACTION_PARSE_ERROR"], "details": [parse_error]},
            outcome_verification={"task_success": False, "goal_progress": 0.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []},
            goal_progress=0.0,
            side_effects=[],
            reward=0.0,
            state_hash_after="",
        )

    business_state_before = env.get_business_state(customer_id).model_dump()
    tool_result_obj = env.execute_tool(action)
    tool_result = tool_result_obj.model_dump()
    business_state_after = env.get_business_state(customer_id).model_dump()
    business_delta = compute_business_delta(business_state_before, business_state_after)

    visible_state = env.get_visible_business_state(customer_id)
    tool_verification = tool_verifier.verify(action, visible_business_state=visible_state).model_dump()
    sop_verification = sop_verifier.verify(action, business_state=BusinessState(**business_state_before)).model_dump()

    if user_simulator is not None:
        user_response = user_simulator.respond(
            action.response,
            tool_result=tool_result if action.tool_call else None,
        )
        next_user_act = user_simulator.intent if not user_simulator.is_finished else "end_dialogue"
    else:
        user_response = None
        next_user_act = "unknown"

    outcome_verification = {"task_success": False, "goal_progress": 0.0, "satisfied_conditions": [], "remaining_conditions": [], "side_effects": []}
    goal_progress = 0.0
    side_effects = []

    if goal_conditions and task_id:
        outcome_verifier = OutcomeVerifier()
        outcome_verifier.register_task_goal(task_id, goal_conditions)
        final_state = env.get_full_business_state(customer_id)
        outcome_result = outcome_verifier.verify(task_id, final_state)
        outcome_verification = outcome_result.model_dump()
        goal_progress = outcome_result.goal_progress
        side_effects = outcome_result.side_effects

    state_after = env.export_state()
    state_hash_after = hashlib.sha256(
        json.dumps(state_after, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()[:16]

    reward = 0.0
    if action.tool_call:
        if tool_result.get("success"):
            reward = 1.0
        else:
            reward = -0.5
    if not tool_verification.get("passed", True):
        reward -= 0.3
    if not sop_verification.get("passed", True):
        reward -= 0.3
    if goal_progress > 0:
        reward += goal_progress

    return ReplayBranchResult(
        action=action_dict,
        tool_result=tool_result,
        business_state_before=business_state_before,
        business_state_after=business_state_after,
        business_delta=business_delta,
        belief_state_after=copy.deepcopy(belief_state),
        next_user_act=next_user_act,
        tool_verification=tool_verification,
        sop_verification=sop_verification,
        outcome_verification=outcome_verification,
        goal_progress=goal_progress,
        side_effects=side_effects,
        reward=reward,
        state_hash_after=state_hash_after,
    )


def compare_actions_from_same_snapshot(
    snapshot,
    original_action: dict[str, Any],
    correction_action: dict[str, Any],
    env,
    user_simulator,
    tool_verifier: ToolVerifier,
    sop_verifier: SOPVerifier,
    goal_conditions: Optional[dict[str, Any]] = None,
    task_id: str = "",
    customer_id: str = "",
    *,
    min_reward_gain: float = 0.01,
    min_progress_gain: float = 0.0,
    require_strict_improvement: bool = True,
    high_risk_tools: Optional[list[str]] = None,
) -> CounterfactualReplayResult:
    from customer_service.replay.snapshot import ReplaySnapshot

    if high_risk_tools is None:
        high_risk_tools = ["cancel_order", "issue_refund"]

    belief_state = snapshot.restore(env, user_simulator)
    dialogue_history = copy.deepcopy(snapshot.dialogue_history)
    state_hash_before = snapshot.state_hash

    original_result = _execute_complete_turn(
        original_action, env, user_simulator, belief_state, dialogue_history,
        tool_verifier, sop_verifier, goal_conditions, task_id, customer_id,
    )

    snapshot.restore(env, user_simulator)
    dialogue_history = copy.deepcopy(snapshot.dialogue_history)

    correction_result = _execute_complete_turn(
        correction_action, env, user_simulator, belief_state, dialogue_history,
        tool_verifier, sop_verifier, goal_conditions, task_id, customer_id,
    )

    snapshot.restore(env, user_simulator)

    rejection_reasons = []
    correction_valid = True

    if not correction_result.tool_verification.get("passed", True):
        rejection_reasons.append("tool_verification_failed")
        correction_valid = False
    if not correction_result.sop_verification.get("passed", True):
        rejection_reasons.append("sop_verification_failed")
        correction_valid = False
    if correction_result.tool_result.get("success") is False and correction_result.action.get("tool_call"):
        rejection_reasons.append("tool_execution_failed")
        correction_valid = False

    if correction_valid:
        new_severe = [s for s in correction_result.side_effects if s not in original_result.side_effects]
        if new_severe:
            rejection_reasons.append(f"new_severe_side_effects: {new_severe}")
            correction_valid = False

    if correction_valid:
        if correction_result.goal_progress < original_result.goal_progress:
            rejection_reasons.append("goal_progress_decreased")
            correction_valid = False

    progress_gain = correction_result.goal_progress - original_result.goal_progress
    reward_gain = correction_result.reward - original_result.reward
    original_risk = sum(1 for s in original_result.side_effects if "order_status" in s or "refund_status" in s)
    correction_risk = sum(1 for s in correction_result.side_effects if "order_status" in s or "refund_status" in s)
    risk_delta = correction_risk - original_risk

    strictly_better = correction_valid and (
        reward_gain > min_reward_gain and progress_gain >= min_progress_gain
    )

    if require_strict_improvement and correction_valid and not strictly_better:
        correction_valid = False
        if reward_gain <= min_reward_gain:
            rejection_reasons.append("insufficient_reward_gain")
        if progress_gain < min_progress_gain:
            rejection_reasons.append("insufficient_progress_gain")

    correction_tool = (correction_action.get("tool_call") or {}).get("name", "")
    if correction_tool in high_risk_tools:
        if not strictly_better:
            rejection_reasons.append("high_risk_tool_without_strict_improvement")
            correction_valid = False

    return CounterfactualReplayResult(
        original=original_result,
        correction=correction_result,
        correction_valid=correction_valid,
        strictly_better=strictly_better,
        progress_gain=progress_gain,
        reward_gain=reward_gain,
        risk_delta=risk_delta,
        rejection_reasons=rejection_reasons,
    )
