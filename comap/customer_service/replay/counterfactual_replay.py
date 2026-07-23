from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from customer_service.schemas import (
    AgentAction,
    BeliefState,
    BusinessState,
    parse_agent_action,
    OutcomeVerificationResult,
)
from customer_service.state_delta import compute_business_delta
from customer_service.belief_tracker import BeliefTracker, classify_user_act
from customer_service.reward import compute_reward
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
    risk_delta: float = 0.0
    rejection_reasons: list[str] = field(default_factory=list)
    snapshot_restored: bool = True
    state_hash_before_original: str = ''
    state_hash_before_correction: str = ''
    state_hash_after_original: str = ''
    state_hash_after_correction: str = ''
    state_hash_after_restore: str = ''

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
    intent: Optional[str] = None,
    tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
    sop_rules: Optional[dict[str, Any]] = None,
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

    user_response = None
    next_user_act = "unknown"

    if user_simulator is not None:
        user_response = user_simulator.respond(
            action.response,
            tool_result=tool_result if action.tool_call else None,
        )
        next_user_act = classify_user_act(user_response) if user_response else ("end_dialogue" if user_simulator.is_finished else "unknown")

    belief_before = BeliefState(**belief_state) if isinstance(belief_state, dict) else belief_state
    tracker = BeliefTracker(tool_schemas=tool_schemas or {}, sop_rules=sop_rules or {})
    belief = tracker.update(belief_before, user_utterance=user_response, tool_result=tool_result if action.tool_call else None, intent=intent)
    belief_state_after = belief.model_dump()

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

    done = user_simulator is not None and user_simulator.is_finished
    success = goal_progress >= 1.0 if goal_conditions else False
    reward = compute_reward(
        action=action,
        tool_success=tool_result.get("success") if action.tool_call else None,
        tool_verification_passed=tool_verification.get("passed"),
        sop_verification_passed=sop_verification.get("passed"),
        outcome=OutcomeVerificationResult(**outcome_verification) if outcome_verification else None,
        done=done,
        success=success,
    )

    return ReplayBranchResult(
        action=action_dict,
        tool_result=tool_result,
        business_state_before=business_state_before,
        business_state_after=business_state_after,
        business_delta=business_delta,
        belief_state_after=belief_state_after,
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
    tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
    sop_rules: Optional[dict[str, Any]] = None,
) -> CounterfactualReplayResult:
    if high_risk_tools is None:
        high_risk_tools = ["cancel_order", "issue_refund"]

    state_hash_before_original = snapshot.state_hash

    snapshot.restore(env, user_simulator)
    belief_state = copy.deepcopy(snapshot.belief_state)
    dialogue_history = copy.deepcopy(snapshot.dialogue_history)
    if isinstance(snapshot.belief_state, dict):
        intent = snapshot.belief_state.get("intent")
    elif hasattr(snapshot.belief_state, "intent"):
        intent = snapshot.belief_state.intent
    else:
        intent = None

    original_result = _execute_complete_turn(
        original_action, env, user_simulator, belief_state, dialogue_history,
        tool_verifier, sop_verifier, goal_conditions, task_id, customer_id,
        intent=intent, tool_schemas=tool_schemas, sop_rules=sop_rules,
    )
    state_hash_after_original = original_result.state_hash_after

    snapshot.restore(env, user_simulator)
    state_hash_before_correction = snapshot.state_hash
    belief_state = copy.deepcopy(snapshot.belief_state)
    dialogue_history = copy.deepcopy(snapshot.dialogue_history)

    assert state_hash_before_original == state_hash_before_correction, (
        f"Branch isolation violated: state_hash_before_original={state_hash_before_original} "
        f"!= state_hash_before_correction={state_hash_before_correction}"
    )

    correction_result = _execute_complete_turn(
        correction_action, env, user_simulator, belief_state, dialogue_history,
        tool_verifier, sop_verifier, goal_conditions, task_id, customer_id,
        intent=intent, tool_schemas=tool_schemas, sop_rules=sop_rules,
    )
    state_hash_after_correction = correction_result.state_hash_after

    snapshot.restore(env, user_simulator)
    state_hash_after_restore = snapshot.state_hash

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
        snapshot_restored=True,
        state_hash_before_original=state_hash_before_original,
        state_hash_before_correction=state_hash_before_correction,
        state_hash_after_original=state_hash_after_original,
        state_hash_after_correction=state_hash_after_correction,
        state_hash_after_restore=state_hash_after_restore,
    )
