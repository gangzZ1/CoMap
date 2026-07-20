from __future__ import annotations

from typing import Any


def compute_policy_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    if not records:
        return _empty_metrics()

    episodes = _group_episodes(records)
    step_metrics = _compute_step_metrics(records)
    episode_metrics = _compute_episode_metrics(episodes)

    return {**step_metrics, **episode_metrics}


def _empty_metrics() -> dict[str, Any]:
    return {
        "json_valid_rate": 0.0,
        "tool_name_accuracy": 0.0,
        "tool_arg_exact_match": 0.0,
        "tool_arg_slot_f1": 0.0,
        "invalid_tool_call_rate": 0.0,
        "sop_violation_rate": 0.0,
        "task_success_rate": 0.0,
        "goal_progress_avg": 0.0,
        "avg_steps": 0.0,
        "unnecessary_tool_calls_avg": 0.0,
        "num_episodes": 0,
        "num_steps": 0,
    }


def _group_episodes(records: list[dict[str, Any]]) -> dict[str, list[dict]]:
    episodes: dict[str, list[dict]] = {}
    for r in records:
        eid = r.get("episode_id", r.get("task_id", "unknown"))
        episodes.setdefault(eid, []).append(r)
    return episodes


def _compute_step_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)

    json_valid = sum(1 for r in records if r.get("parse_success", True))

    tool_call_steps = [r for r in records if r.get("agent_action", {}).get("tool_call")]
    num_tool_calls = len(tool_call_steps)

    tool_name_correct = 0
    tool_arg_em = 0
    tool_arg_slot_f1_total = 0.0
    invalid_tool_calls = 0
    sop_violations = 0

    for r in tool_call_steps:
        action = r.get("agent_action", {})
        tc = action.get("tool_call", {})
        tool_name = tc.get("name", "")

        tool_ver = r.get("tool_verification", {})
        sop_ver = r.get("sop_verification", {})

        if tool_ver.get("passed", True):
            tool_name_correct += 1
        else:
            invalid_tool_calls += 1

        if not sop_ver.get("passed", True):
            sop_violations += 1

        if tool_ver.get("passed", True) and tc.get("arguments"):
            tool_result = r.get("tool_result") or {}
            if isinstance(tool_result, dict) and tool_result.get("success"):
                tool_arg_em += 1
                tool_arg_slot_f1_total += 1.0

    tool_name_accuracy = tool_name_correct / max(num_tool_calls, 1)
    tool_arg_exact_match = tool_arg_em / max(num_tool_calls, 1)
    tool_arg_slot_f1 = tool_arg_slot_f1_total / max(num_tool_calls, 1)
    invalid_tool_rate = invalid_tool_calls / max(total, 1)
    sop_violation_rate = sop_violations / max(total, 1)

    return {
        "json_valid_rate": json_valid / max(total, 1),
        "tool_name_accuracy": tool_name_accuracy,
        "tool_arg_exact_match": tool_arg_exact_match,
        "tool_arg_slot_f1": tool_arg_slot_f1,
        "invalid_tool_call_rate": invalid_tool_rate,
        "sop_violation_rate": sop_violation_rate,
        "num_steps": total,
        "num_tool_calls": num_tool_calls,
        "num_invalid_tool_calls": invalid_tool_calls,
        "num_sop_violations": sop_violations,
    }


def _compute_episode_metrics(episodes: dict[str, list[dict]]) -> dict[str, Any]:
    num_episodes = len(episodes)
    success_count = 0
    total_goal_progress = 0.0
    total_steps = 0
    total_unnecessary_tools = 0

    for eid, steps in episodes.items():
        ep_success = any(s.get("success") for s in steps)
        if ep_success:
            success_count += 1

        ep_goal_progress = 0.0
        for s in steps:
            ov = s.get("outcome_verification")
            if isinstance(ov, dict):
                ep_goal_progress = max(ep_goal_progress, ov.get("goal_progress", 0.0))
        total_goal_progress += ep_goal_progress

        ep_steps = len(steps)
        total_steps += ep_steps

        ep_tool_calls = sum(1 for s in steps if s.get("agent_action", {}).get("tool_call"))
        if ep_success and ep_tool_calls > 0:
            pass
        unnecessary = sum(
            1 for s in steps
            if s.get("agent_action", {}).get("tool_call")
            and not s.get("tool_verification", {}).get("passed", True)
        )
        total_unnecessary_tools += unnecessary

    return {
        "task_success_rate": success_count / max(num_episodes, 1),
        "success_count": success_count,
        "goal_progress_avg": total_goal_progress / max(num_episodes, 1),
        "avg_steps": total_steps / max(num_episodes, 1),
        "unnecessary_tool_calls_avg": total_unnecessary_tools / max(num_episodes, 1),
        "num_episodes": num_episodes,
    }


def compute_cost_metrics(
    *,
    num_trajectories: int = 0,
    wm_training_seconds: float = 0.0,
    policy_training_seconds: float = 0.0,
    total_inference_tokens: int = 0,
    correction_candidates: int = 0,
    correction_verified: int = 0,
) -> dict[str, Any]:
    return {
        "num_trajectories": num_trajectories,
        "wm_training_seconds": wm_training_seconds,
        "policy_training_seconds": policy_training_seconds,
        "wm_training_hours": wm_training_seconds / 3600.0,
        "policy_training_hours": policy_training_seconds / 3600.0,
        "total_inference_tokens": total_inference_tokens,
        "correction_candidates": correction_candidates,
        "correction_verified": correction_verified,
        "correction_replay_pass_rate": correction_verified / max(correction_candidates, 1),
    }


def aggregate_round_metrics(
    all_round_metrics: list[dict[str, Any]],
) -> dict[str, Any]:
    if not all_round_metrics:
        return {"rounds": [], "improvement": {}, "num_rounds": 0}

    first = all_round_metrics[0].get("policy_metrics", {})
    last = all_round_metrics[-1].get("policy_metrics", {})

    improvement = {}
    for key in ["task_success_rate", "goal_progress_avg", "json_valid_rate", "tool_name_accuracy"]:
        v_first = first.get(key, 0.0)
        v_last = last.get(key, 0.0)
        improvement[key] = {
            "first_round": v_first,
            "last_round": v_last,
            "delta": v_last - v_first,
        }

    wm_forgetting = None
    wm_rounds = [r for r in all_round_metrics if "wm_metrics" in r]
    if len(wm_rounds) >= 2:
        first_wm = wm_rounds[0].get("wm_metrics", {}).get("business_delta_metrics", {}).get("business_delta_exact_match", 0.0)
        last_wm = wm_rounds[-1].get("wm_metrics", {}).get("business_delta_metrics", {}).get("business_delta_exact_match", 0.0)
        wm_forgetting = first_wm - last_wm

    return {
        "rounds": all_round_metrics,
        "improvement": improvement,
        "wm_forgetting": wm_forgetting,
        "num_rounds": len(all_round_metrics),
    }
