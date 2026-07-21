from __future__ import annotations

from typing import Any

from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot


def replay_uncertain_or_corrected_actions(
    *,
    snapshot,
    original_action: dict,
    correction_action: dict,
    env,
    user_simulator=None,
    verifiers=None,
    config: dict,
    **kwargs,
) -> Any:
    replay_cfg = config.get("replay", {})
    return compare_actions_from_same_snapshot(
        snapshot,
        original_action,
        correction_action,
        env,
        user_simulator,
        verifiers,
        goal_conditions=kwargs.get("goal_conditions"),
        task_id=kwargs.get("task_id", ""),
        customer_id=kwargs.get("customer_id", ""),
        min_reward_gain=replay_cfg.get("min_reward_gain", 0.01),
        min_progress_gain=replay_cfg.get("min_progress_gain", 0.0),
        require_strict_improvement=replay_cfg.get("require_strict_improvement", True),
        high_risk_tools=replay_cfg.get("high_risk_tools"),
    )
