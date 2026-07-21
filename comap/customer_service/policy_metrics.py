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
        "transfer_to_human_rate": 0.0,
        "irreversible_side_effect_rate": 0.0,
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

    transfer_to_human = sum(
        1 for r in records
        if r.get("agent_action", {}).get("strategy", "").lower() in ("transfer_to_human", "escalate", "handoff")
    )

    return {
        "json_valid_rate": json_valid / max(total, 1),
        "tool_name_accuracy": tool_name_accuracy,
        "tool_arg_exact_match": tool_arg_exact_match,
        "tool_arg_slot_f1": tool_arg_slot_f1,
        "invalid_tool_call_rate": invalid_tool_rate,
        "sop_violation_rate": sop_violation_rate,
        "transfer_to_human_rate": transfer_to_human / max(total, 1),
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
    episodes_with_irreversible_side_effects = 0

    irreversible_keywords = ("order_status", "refund_status", "payment_status")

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

        has_irreversible = False
        for s in steps:
            ov = s.get("outcome_verification")
            if isinstance(ov, dict):
                side_effects = ov.get("side_effects", [])
                if any(kw in str(se) for se in side_effects for kw in irreversible_keywords):
                    has_irreversible = True
                    break
        if has_irreversible and not ep_success:
            episodes_with_irreversible_side_effects += 1

    return {
        "task_success_rate": success_count / max(num_episodes, 1),
        "success_count": success_count,
        "goal_progress_avg": total_goal_progress / max(num_episodes, 1),
        "avg_steps": total_steps / max(num_episodes, 1),
        "unnecessary_tool_calls_avg": total_unnecessary_tools / max(num_episodes, 1),
        "irreversible_side_effect_rate": episodes_with_irreversible_side_effects / max(num_episodes, 1),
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
    successful_tasks: int = 0,
    replay_overhead_seconds: float = 0.0,
    total_model_calls: int = 0,
) -> dict[str, Any]:
    total_training_seconds = wm_training_seconds + policy_training_seconds
    cost_per_success = total_training_seconds / max(successful_tasks, 1)
    return {
        "num_trajectories": num_trajectories,
        "wm_training_seconds": wm_training_seconds,
        "policy_training_seconds": policy_training_seconds,
        "wm_training_hours": wm_training_seconds / 3600.0,
        "policy_training_hours": policy_training_seconds / 3600.0,
        "total_inference_tokens": total_inference_tokens,
        "total_model_calls": total_model_calls,
        "model_calls_per_task": total_model_calls / max(num_trajectories, 1),
        "correction_candidates": correction_candidates,
        "correction_verified": correction_verified,
        "correction_replay_pass_rate": correction_verified / max(correction_candidates, 1),
        "cost_per_successful_task_seconds": cost_per_success,
        "replay_overhead_seconds": replay_overhead_seconds,
    }


def compute_gate_metrics(gate_records: list[dict[str, Any]]) -> dict[str, Any]:
    if not gate_records:
        return {"avg_disagreement": 0.0, "gate_coverage_rate": 0.0, "gate_reject_rate": 0.0, "replay_trigger_rate": 0.0, "high_confidence_error_rate": 0.0, "auroc_disagreement_vs_error": 0.0, "ece": 0.0}
    total = len(gate_records)
    disagreements = [r.get("total_disagreement", 0.0) for r in gate_records]
    decisions = [r.get("gate_decision", "accept_prediction") for r in gate_records]
    accept_count = sum(1 for d in decisions if d == "accept_prediction")
    replay_count = sum(1 for d in decisions if d == "require_replay")
    reject_count = sum(1 for d in decisions if d in ("reject_or_regenerate", "reject_invalid_json", "reject_invalid_tool"))

    high_confidence_errors = 0
    low_disagreement_count = 0
    for r in gate_records:
        if r.get("total_disagreement", 0.0) <= 0.15:
            low_disagreement_count += 1
            if r.get("wm_error", False):
                high_confidence_errors += 1
    high_confidence_error_rate = high_confidence_errors / max(low_disagreement_count, 1)

    auroc = _compute_auroc(disagreements, [r.get("wm_error", False) for r in gate_records])
    ece = _compute_ece(
        [1.0 - r.get("total_disagreement", 0.0) for r in gate_records],
        [not r.get("wm_error", False) for r in gate_records],
    )

    return {
        "avg_disagreement": sum(disagreements) / max(total, 1),
        "gate_coverage_rate": (accept_count + replay_count) / max(total, 1),
        "gate_reject_rate": reject_count / max(total, 1),
        "replay_trigger_rate": replay_count / max(total, 1),
        "high_confidence_error_rate": high_confidence_error_rate,
        "auroc_disagreement_vs_error": auroc,
        "ece": ece,
        "num_accept": accept_count,
        "num_replay": replay_count,
        "num_reject": reject_count,
    }


def compute_replay_metrics(replay_results: list[dict[str, Any]]) -> dict[str, Any]:
    if not replay_results:
        return {"correction_candidate_count": 0, "replay_pass_rate": 0.0, "strict_improvement_rate": 0.0, "avg_progress_gain": 0.0, "avg_reward_gain": 0.0, "side_effect_rejection_rate": 0.0}
    total = len(replay_results)
    valid = [r for r in replay_results if r.get("correction_valid")]
    strictly_better = [r for r in replay_results if r.get("strictly_better")]
    side_effect_rejected = [r for r in replay_results if "new_severe_side_effects" in str(r.get("rejection_reasons", []))]
    progress_gains = [r.get("progress_gain", 0.0) for r in replay_results]
    reward_gains = [r.get("reward_gain", 0.0) for r in replay_results]
    return {
        "correction_candidate_count": total,
        "replay_pass_rate": len(valid) / max(total, 1),
        "strict_improvement_rate": len(strictly_better) / max(total, 1),
        "avg_progress_gain": sum(progress_gains) / max(total, 1),
        "avg_reward_gain": sum(reward_gains) / max(total, 1),
        "side_effect_rejection_rate": len(side_effect_rejected) / max(total, 1),
    }


def _compute_auroc(scores: list[float], labels: list[bool]) -> float:
    if not scores or not any(labels) or all(labels):
        return 0.0
    paired = sorted(zip(scores, labels), key=lambda x: x[0], reverse=True)
    tp = 0
    fp = 0
    tpr_prev = 0.0
    fpr_prev = 0.0
    auc = 0.0
    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    for i, (score, label) in enumerate(paired):
        if label:
            tp += 1
        else:
            fp += 1
        tpr = tp / n_pos
        fpr = fp / n_neg
        auc += (fpr - fpr_prev) * (tpr + tpr_prev) / 2
        tpr_prev = tpr
        fpr_prev = fpr
    return auc


def _compute_ece(confidences: list[float], corrects: list[bool], n_bins: int = 10) -> float:
    if not confidences:
        return 0.0
    bin_size = 1.0 / n_bins
    ece = 0.0
    for i in range(n_bins):
        lo = i * bin_size
        hi = (i + 1) * bin_size
        mask = [(lo <= c < hi) for c in confidences]
        count = sum(mask)
        if count == 0:
            continue
        avg_conf = sum(c for c, m in zip(confidences, mask) if m) / count
        avg_acc = sum(1.0 for c, m in zip(corrects, mask) if m) / count
        ece += abs(avg_acc - avg_conf) * count / len(confidences)
    return ece


def compute_wm_calibration_metrics(
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    if not records:
        return {"goal_progress_mae": 0.0, "terminal_success_brier_score": 0.0}

    progress_errors = []
    brier_scores = []

    for r in records:
        wm_pred = r.get("wm_prediction")
        if not wm_pred or not isinstance(wm_pred, dict):
            continue

        pred_progress = wm_pred.get("goal_progress", 0.0)
        actual_progress = 0.0
        ov = r.get("outcome_verification")
        if isinstance(ov, dict):
            actual_progress = ov.get("goal_progress", 0.0)
        progress_errors.append(abs(pred_progress - actual_progress))

        pred_terminal_success = wm_pred.get("terminal_success_probability", 0.0)
        actual_success = float(r.get("success", False))
        brier_scores.append((pred_terminal_success - actual_success) ** 2)

    return {
        "goal_progress_mae": sum(progress_errors) / max(len(progress_errors), 1),
        "terminal_success_brier_score": sum(brier_scores) / max(len(brier_scores), 1),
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
