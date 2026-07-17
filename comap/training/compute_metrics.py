from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import read_jsonl


def compute_policy_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"total_steps": 0}

    json_valid = 0
    tool_name_correct = 0
    tool_calls = 0
    invalid_tool_calls = 0
    sop_violations = 0
    task_successes = 0
    episodes: dict[str, dict[str, Any]] = {}

    for record in records:
        episode_id = record.get("episode_id", "unknown")
        if episode_id not in episodes:
            episodes[episode_id] = {"success": False, "steps": 0, "done": False}
        episodes[episode_id]["steps"] += 1

        if record.get("done"):
            episodes[episode_id]["done"] = True
            if record.get("success"):
                episodes[episode_id]["success"] = True

        action = record.get("agent_action", {})
        if isinstance(action, dict) and "strategy" in action and "response" in action:
            json_valid += 1

        if action.get("tool_call"):
            tool_calls += 1
            tool_ver = record.get("tool_verification", {})
            if not tool_ver.get("passed", True):
                invalid_tool_calls += 1

        sop_ver = record.get("sop_verification", {})
        if not sop_ver.get("passed", True):
            sop_violations += 1

    for ep in episodes.values():
        if ep["success"]:
            task_successes += 1

    num_episodes = len(episodes)
    avg_steps = sum(ep["steps"] for ep in episodes.values()) / max(num_episodes, 1)

    return {
        "total_steps": total,
        "num_episodes": num_episodes,
        "json_valid_rate": json_valid / max(total, 1),
        "tool_calls": tool_calls,
        "invalid_tool_call_rate": invalid_tool_calls / max(tool_calls, 1),
        "sop_violation_rate": sop_violations / max(total, 1),
        "task_success_rate": task_successes / max(num_episodes, 1),
        "avg_steps_per_episode": avg_steps,
    }


def compute_wm_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {"total_steps": 0}

    pred_business = 0
    pred_belief = 0
    business_exact_match = 0
    business_delta_f1_total = 0.0
    belief_f1_total = 0.0
    next_act_correct = 0
    next_act_total = 0

    for record in records:
        pred_biz = record.get("pred_business_state_after")
        true_biz = record.get("business_state_after")
        if pred_biz and true_biz:
            pred_business += 1
            delta_pred = record.get("pred_business_delta", {})
            delta_true = record.get("business_state_delta", {})
            if delta_pred == delta_true:
                business_exact_match += 1
            if delta_true:
                pred_keys = set((delta_pred or {}).keys())
                true_keys = set(delta_true.keys())
                if true_keys:
                    precision = len(pred_keys & true_keys) / max(len(pred_keys), 1)
                    recall = len(pred_keys & true_keys) / max(len(true_keys), 1)
                    if precision + recall > 0:
                        business_delta_f1_total += 2 * precision * recall / (precision + recall)

        pred_bel = record.get("pred_belief_state_after")
        true_bel = record.get("belief_state_after")
        if pred_bel and true_bel:
            pred_belief += 1
            correct_fields = 0
            total_fields = 0
            for key in set(list(pred_bel.keys()) + list(true_bel.keys())):
                total_fields += 1
                if pred_bel.get(key) == true_bel.get(key):
                    correct_fields += 1
            if total_fields > 0:
                belief_f1_total += correct_fields / total_fields

        pred_next = (record.get("pred_belief_state_after") or {}).get("next_user_act")
        true_next = (record.get("belief_state_after") or {}).get("next_user_act")
        if true_next is not None:
            next_act_total += 1
            if pred_next == true_next:
                next_act_correct += 1

    return {
        "total_steps": total,
        "business_delta_exact_match": business_exact_match / max(pred_business, 1),
        "business_delta_f1": business_delta_f1_total / max(pred_business, 1),
        "belief_field_f1": belief_f1_total / max(pred_belief, 1),
        "next_user_act_accuracy": next_act_correct / max(next_act_total, 1),
    }


def compare_experiments(output_dirs: list[str]) -> dict[str, dict[str, Any]]:
    comparison = {}
    for output_dir in output_dirs:
        path = Path(output_dir).expanduser().resolve()
        name = path.name
        trajectory_path = path / "rollout.jsonl"
        if trajectory_path.exists():
            records = list(read_jsonl(str(trajectory_path)))
            comparison[name] = {
                "policy": compute_policy_metrics(records),
                "world_model": compute_wm_metrics(records),
            }
        else:
            comparison[name] = {"error": f"No rollout.jsonl found in {path}"}
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute and compare experiment metrics.")
    parser.add_argument("output_dirs", nargs="+", help="Experiment output directories to compare.")
    parser.add_argument("--output", default=None, help="Output JSON path for comparison table.")
    args = parser.parse_args()

    comparison = compare_experiments(args.output_dirs)
    print(json.dumps(comparison, indent=2, ensure_ascii=False))

    if args.output:
        from common import write_json
        write_json(comparison, args.output)


if __name__ == "__main__":
    main()
