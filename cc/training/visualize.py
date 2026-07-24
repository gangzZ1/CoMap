from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from common import read_jsonl


def collect_policy_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {}

    json_valid = 0
    tool_name_correct = 0
    tool_calls = 0
    invalid_tool_calls = 0
    sop_violations = 0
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

    num_episodes = len(episodes)
    task_successes = sum(1 for ep in episodes.values() if ep["success"])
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


def collect_wm_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(records)
    if total == 0:
        return {}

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
            correct_fields = sum(
                1 for k in set(list(pred_bel.keys()) + list(true_bel.keys()))
                if pred_bel.get(k) == true_bel.get(k)
            )
            total_fields = len(set(list(pred_bel.keys()) + list(true_bel.keys())))
            if total_fields > 0:
                belief_f1_total += correct_fields / total_fields

        pred_next = (record.get("pred_belief_state_after") or {}).get("next_user_act")
        true_next = (record.get("belief_state_after") or {}).get("next_user_act")
        if true_next is not None:
            next_act_total += 1
            if pred_next == true_next:
                next_act_correct += 1

    return {
        "business_delta_exact_match": business_exact_match / max(pred_business, 1),
        "business_delta_f1": business_delta_f1_total / max(pred_business, 1),
        "belief_field_f1": belief_f1_total / max(pred_belief, 1),
        "next_user_act_accuracy": next_act_correct / max(next_act_total, 1),
    }


def collect_error_distribution(records: list[dict[str, Any]]) -> dict[str, int]:
    error_counts: dict[str, int] = {}
    for record in records:
        for ver_key in ("tool_verification", "sop_verification"):
            ver = record.get(ver_key, {})
            if not ver.get("passed", True):
                for code in ver.get("error_codes", []):
                    error_counts[code] = error_counts.get(code, 0) + 1
    return error_counts


def collect_step_reward_curve(records: list[dict[str, Any]]) -> dict[str, list[float]]:
    episode_curves: dict[str, list[float]] = {}
    for record in records:
        eid = record.get("episode_id", "unknown")
        if eid not in episode_curves:
            episode_curves[eid] = []
        episode_curves[eid].append(record.get("reward", 0.0))

    max_len = max((len(v) for v in episode_curves.values()), default=0)
    if max_len == 0:
        return {"steps": [], "mean_reward": [], "std_reward": []}

    aligned: list[list[float]] = []
    for curve in episode_curves.values():
        padded = curve + [0.0] * (max_len - len(curve))
        aligned.append(padded)

    import numpy as np
    arr = np.array(aligned)
    steps = list(range(1, max_len + 1))
    mean_reward = arr.mean(axis=0).tolist()
    std_reward = arr.std(axis=0).tolist()

    return {"steps": steps, "mean_reward": mean_reward, "std_reward": std_reward}


def collect_round_metrics(output_root: str | Path, num_rounds: int = 3) -> dict[str, list[dict]]:
    output_root = Path(output_root).expanduser().resolve()
    round_data: dict[str, list[dict]] = {"policy": [], "wm": []}

    for rid in range(num_rounds):
        rollout_path = output_root / f"tau3_round_{rid}_rollout" / "rollout.jsonl"
        if rollout_path.exists():
            records = list(read_jsonl(str(rollout_path)))
            round_data["policy"].append(collect_policy_metrics(records))
            round_data["wm"].append(collect_wm_metrics(records))
        else:
            round_data["policy"].append({})
            round_data["wm"].append({})

    return round_data


def plot_experiment_comparison(
    experiment_dirs: dict[str, str],
    output_path: Optional[str] = None,
    show: bool = True,
):
    import matplotlib
    matplotlib.use("Agg" if not show else "TkAgg")
    import matplotlib.pyplot as plt

    names = list(experiment_dirs.keys())
    dirs = list(experiment_dirs.values())

    task_success = []
    json_valid = []
    invalid_tool = []
    sop_violation = []
    avg_steps = []

    for d in dirs:
        path = Path(d).expanduser().resolve() / "rollout.jsonl"
        if path.exists():
            records = list(read_jsonl(str(path)))
            m = collect_policy_metrics(records)
            task_success.append(m.get("task_success_rate", 0))
            json_valid.append(m.get("json_valid_rate", 0))
            invalid_tool.append(m.get("invalid_tool_call_rate", 0))
            sop_violation.append(m.get("sop_violation_rate", 0))
            avg_steps.append(m.get("avg_steps_per_episode", 0))
        else:
            task_success.append(0)
            json_valid.append(0)
            invalid_tool.append(0)
            sop_violation.append(0)
            avg_steps.append(0)

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Experiment Comparison", fontsize=16, fontweight="bold")

    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]

    ax = axes[0, 0]
    bars = ax.bar(names, task_success, color=colors[:len(names)])
    ax.set_title("Task Success Rate")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    for bar, val in zip(bars, task_success):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=30)

    ax = axes[0, 1]
    bars = ax.bar(names, json_valid, color=colors[:len(names)])
    ax.set_title("JSON Valid Rate")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    for bar, val in zip(bars, json_valid):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                f"{val:.2f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=30)

    ax = axes[0, 2]
    bars = ax.bar(names, invalid_tool, color=colors[:len(names)])
    ax.set_title("Invalid Tool Call Rate (lower is better)")
    ax.set_ylim(0, max(invalid_tool) * 1.3 + 0.01)
    ax.set_ylabel("Rate")
    for bar, val in zip(bars, invalid_tool):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=30)

    ax = axes[1, 0]
    bars = ax.bar(names, sop_violation, color=colors[:len(names)])
    ax.set_title("SOP Violation Rate (lower is better)")
    ax.set_ylim(0, max(sop_violation) * 1.3 + 0.01)
    ax.set_ylabel("Rate")
    for bar, val in zip(bars, sop_violation):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=30)

    ax = axes[1, 1]
    bars = ax.bar(names, avg_steps, color=colors[:len(names)])
    ax.set_title("Avg Steps per Episode (lower is better)")
    ax.set_ylabel("Steps")
    for bar, val in zip(bars, avg_steps):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,
                f"{val:.1f}", ha="center", va="bottom", fontsize=9)
    ax.tick_params(axis="x", rotation=30)

    ax = axes[1, 2]
    all_rates = {
        "Task Success": task_success,
        "JSON Valid": json_valid,
    }
    x = list(range(len(names)))
    width = 0.3
    for i, (label, values) in enumerate(all_rates.items()):
        offset = (i - 0.5) * width
        ax.bar([xi + offset for xi in x], values, width, label=label, color=colors[i])
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=30)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Rate")
    ax.set_title("Key Rates Overview")
    ax.legend()

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_round_evolution(
    output_root: str,
    num_rounds: int = 3,
    output_path: Optional[str] = None,
    show: bool = True,
):
    import matplotlib
    matplotlib.use("Agg" if not show else "TkAgg")
    import matplotlib.pyplot as plt
    import numpy as np

    round_data = collect_round_metrics(output_root, num_rounds)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle("Co-Evolution Across Rounds", fontsize=16, fontweight="bold")

    rounds = list(range(num_rounds))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2"]

    ax = axes[0, 0]
    tsr = [r.get("task_success_rate", 0) for r in round_data["policy"]]
    ax.plot(rounds, tsr, "o-", color=colors[0], linewidth=2, markersize=8)
    ax.set_title("Task Success Rate")
    ax.set_xlabel("Round")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(rounds)
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    jvr = [r.get("json_valid_rate", 0) for r in round_data["policy"]]
    ax.plot(rounds, jvr, "s-", color=colors[1], linewidth=2, markersize=8)
    ax.set_title("JSON Valid Rate")
    ax.set_xlabel("Round")
    ax.set_ylabel("Rate")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(rounds)
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ivr = [r.get("invalid_tool_call_rate", 0) for r in round_data["policy"]]
    svr = [r.get("sop_violation_rate", 0) for r in round_data["policy"]]
    ax.plot(rounds, ivr, "o-", color=colors[2], linewidth=2, markersize=8, label="Invalid Tool Rate")
    ax.plot(rounds, svr, "s--", color=colors[3], linewidth=2, markersize=8, label="SOP Violation Rate")
    ax.set_title("Error Rates (lower is better)")
    ax.set_xlabel("Round")
    ax.set_ylabel("Rate")
    ax.set_xticks(rounds)
    ax.legend()
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    bdf = [r.get("business_delta_f1", 0) for r in round_data["wm"]]
    bff = [r.get("belief_field_f1", 0) for r in round_data["wm"]]
    nua = [r.get("next_user_act_accuracy", 0) for r in round_data["wm"]]
    ax.plot(rounds, bdf, "o-", color=colors[0], linewidth=2, markersize=8, label="Business Delta F1")
    ax.plot(rounds, bff, "s-", color=colors[1], linewidth=2, markersize=8, label="Belief Field F1")
    ax.plot(rounds, nua, "^-", color=colors[2], linewidth=2, markersize=8, label="Next User Act Acc")
    ax.set_title("World Model Metrics")
    ax.set_xlabel("Round")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(rounds)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_error_distribution(
    experiment_dirs: dict[str, str],
    output_path: Optional[str] = None,
    show: bool = True,
):
    import matplotlib
    matplotlib.use("Agg" if not show else "TkAgg")
    import matplotlib.pyplot as plt
    import numpy as np

    names = list(experiment_dirs.keys())
    dirs = list(experiment_dirs.values())

    all_error_codes: set[str] = set()
    per_exp: list[dict[str, int]] = []
    for d in dirs:
        path = Path(d).expanduser().resolve() / "rollout.jsonl"
        if path.exists():
            records = list(read_jsonl(str(path)))
            errors = collect_error_distribution(records)
            per_exp.append(errors)
            all_error_codes.update(errors.keys())
        else:
            per_exp.append({})

    sorted_codes = sorted(all_error_codes)
    if not sorted_codes:
        print("No errors found.")
        return

    fig, ax = plt.subplots(figsize=(14, 7))
    colors = plt.cm.Set3(np.linspace(0, 1, len(names)))
    x = np.arange(len(sorted_codes))
    width = 0.8 / max(len(names), 1)

    for i, (name, errors) in enumerate(zip(names, per_exp)):
        values = [errors.get(code, 0) for code in sorted_codes]
        offset = (i - len(names) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, label=name, color=colors[i])
        for bar, val in zip(bars, values):
            if val > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                        str(val), ha="center", va="bottom", fontsize=8)

    ax.set_xlabel("Error Code")
    ax.set_ylabel("Count")
    ax.set_title("Error Code Distribution by Experiment")
    ax.set_xticks(x)
    ax.set_xticklabels(sorted_codes, rotation=35, ha="right")
    ax.legend()

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_reward_curve(
    experiment_dirs: dict[str, str],
    output_path: Optional[str] = None,
    show: bool = True,
):
    import matplotlib
    matplotlib.use("Agg" if not show else "TkAgg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(12, 6))
    colors = ["#4C72B0", "#55A868", "#C44E52", "#8172B2", "#CCB974", "#64B5CD"]

    for i, (name, d) in enumerate(experiment_dirs.items()):
        path = Path(d).expanduser().resolve() / "rollout.jsonl"
        if not path.exists():
            continue
        records = list(read_jsonl(str(path)))
        curve = collect_step_reward_curve(records)
        if not curve["steps"]:
            continue
        steps = np.array(curve["steps"])
        mean = np.array(curve["mean_reward"])
        std = np.array(curve["std_reward"])
        ax.plot(steps, mean, "o-", color=colors[i % len(colors)], linewidth=2, markersize=5, label=name)
        ax.fill_between(steps, mean - std, mean + std, color=colors[i % len(colors)], alpha=0.15)

    ax.set_xlabel("Step")
    ax.set_ylabel("Reward")
    ax.set_title("Reward Curve per Step (mean +/- std)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_wm_training_curves(
    wm_output_dir: str,
    output_path: Optional[str] = None,
    show: bool = True,
):
    import matplotlib
    matplotlib.use("Agg" if not show else "TkAgg")
    import matplotlib.pyplot as plt

    wm_path = Path(wm_output_dir).expanduser().resolve()
    metrics_path = wm_path / "wm_metrics.json"
    if not metrics_path.exists():
        print(f"No wm_metrics.json found at {metrics_path}")
        return

    from common import read_json
    metrics = read_json(str(metrics_path))

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle("World Model Training Curves", fontsize=14, fontweight="bold")

    epochs = [m["epoch"] for m in metrics]
    total_loss = [m["avg_loss"] for m in metrics]
    hard_loss = [m.get("loss_hard", 0) for m in metrics]
    kd_loss = [m.get("loss_kd", 0) for m in metrics]

    axes[0].plot(epochs, total_loss, "o-", color="#4C72B0", linewidth=2)
    axes[0].set_title("Total Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, hard_loss, "s-", color="#55A868", linewidth=2, label="Hard CE Loss")
    axes[1].plot(epochs, kd_loss, "^--", color="#C44E52", linewidth=2, label="KD Loss")
    axes[1].set_title("Loss Components")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    if len(total_loss) > 1:
        delta = [total_loss[i] - total_loss[i - 1] for i in range(1, len(total_loss))]
        axes[2].bar(range(1, len(delta) + 1), delta, color="#8172B2")
        axes[2].set_title("Loss Change per Epoch")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel("Delta Loss")
        axes[2].axhline(y=0, color="black", linestyle="--", linewidth=0.5)
        axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def plot_policy_training_curves(
    policy_output_dir: str,
    output_path: Optional[str] = None,
    show: bool = True,
):
    import matplotlib
    matplotlib.use("Agg" if not show else "TkAgg")
    import matplotlib.pyplot as plt

    policy_path = Path(policy_output_dir).expanduser().resolve()
    metrics_path = policy_path / "metrics.json"
    if not metrics_path.exists():
        print(f"No metrics.json found at {metrics_path}")
        return

    from common import read_json
    metrics = read_json(str(metrics_path))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("Policy SFT Training Curves", fontsize=14, fontweight="bold")

    epochs = [m["epoch"] for m in metrics]
    train_loss = [m["train_loss"] for m in metrics]
    val_loss = [m["val_loss"] for m in metrics]

    axes[0].plot(epochs, train_loss, "o-", color="#4C72B0", linewidth=2, label="Train Loss")
    axes[0].plot(epochs, val_loss, "s--", color="#C44E52", linewidth=2, label="Val Loss")
    axes[0].set_title("Loss Curves")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    if len(train_loss) > 1:
        import numpy as np
        gap = [t - v for t, v in zip(train_loss, val_loss)]
        axes[1].bar(epochs, gap, color=["#55A868" if g >= 0 else "#C44E52" for g in gap])
        axes[1].set_title("Train-Val Gap (overfitting indicator)")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Train Loss - Val Loss")
        axes[1].axhline(y=0, color="black", linestyle="--", linewidth=0.5)
        axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if output_path:
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        print(f"Saved to {output_path}")
    if show:
        plt.show()
    plt.close(fig)


def generate_demo_data(output_dir: str, num_episodes: int = 20, num_steps: int = 8, seed: int = 42):
    import random
    import json
    from common import write_jsonl

    random.seed(seed)
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    tools = ["verify_customer", "query_order", "cancel_order", "check_return_eligibility", "issue_refund"]
    error_codes_list = [
        "UNKNOWN_TOOL", "MISSING_REQUIRED_PARAM", "PRECONDITION_VIOLATION",
        "SOP_PRECONDITION_NOT_MET", "SOP_MISSING_PREREQUISITE",
        "TOOL_EXECUTION_FAILED", "PARAM_TYPE_ERROR",
    ]

    records = []
    for ep in range(num_episodes):
        episode_success = random.random() < 0.5
        for step in range(num_steps):
            is_last = step == num_steps - 1
            if is_last:
                success = episode_success
                done = True
            else:
                success = False
                done = False

            has_tool = random.random() < 0.7
            if has_tool:
                tool_name = random.choice(tools)
                json_valid = random.random() < 0.85
                if json_valid:
                    action = {
                        "strategy": f"step_{step}",
                        "tool_call": {"name": tool_name, "arguments": {"order_id": f"A{1000+ep}"}},
                        "response": "Processing your request.",
                    }
                    tool_passed = random.random() < 0.8
                    sop_passed = random.random() < 0.75
                else:
                    action = {"strategy": f"step_{step}", "bad_field": True}
                    tool_passed = False
                    sop_passed = random.random() < 0.9
            else:
                action = {
                    "strategy": f"step_{step}",
                    "tool_call": None,
                    "response": "How can I help?",
                }
                json_valid = True
                tool_passed = True
                sop_passed = True

            tool_ver = {"passed": tool_passed}
            if not tool_passed:
                tool_ver["error_codes"] = [random.choice(error_codes_list[:3])]

            sop_ver = {"passed": sop_passed}
            if not sop_passed:
                sop_ver["error_codes"] = [random.choice(error_codes_list[3:])]

            record = {
                "task_name": "tau3_retail",
                "task_id": f"T{ep:04d}",
                "episode_id": f"T{ep:04d}",
                "round_id": 0,
                "step_id": step,
                "goal": random.choice(["cancel_order", "query_order", "return_order"]),
                "dialogue_history": [
                    {"role": "user", "content": "I need help"},
                    {"role": "assistant", "content": "Sure"},
                ],
                "agent_action": action,
                "tool_result": {"success": tool_passed, "tool_name": tool_name if has_tool else "none", "result_data": {}, "error_message": None if tool_passed else "error"},
                "business_state_before": {"order_status": "pending"},
                "business_state_after": {"order_status": "cancelled"} if success and is_last else {"order_status": "pending"},
                "business_state_delta": {"order_status": {"before": "pending", "after": "cancelled"}} if success and is_last else {},
                "belief_state_before": {"intent": "cancel_order", "known_slots": {"order_id": f"A{1000+ep}"}},
                "belief_state_after": {"intent": "cancel_order", "known_slots": {"order_id": f"A{1000+ep}"}, "next_user_act": "acknowledge"},
                "reward": 1.0 if success and is_last else (0.1 if tool_passed else 0.0),
                "done": done,
                "success": success,
                "policy_ckpt": "base",
                "schema_version": "1.0",
                "trajectory_source": "demo",
                "tool_verification": tool_ver,
                "sop_verification": sop_ver,
            }
            records.append(record)

    write_jsonl(records, str(output_path / "rollout.jsonl"))
    print(f"Generated {len(records)} demo records in {output_path / 'rollout.jsonl'}")
    return str(output_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize experiment results.")
    sub = parser.add_subparsers(dest="command")

    p_compare = sub.add_parser("compare", help="Compare multiple experiments side by side.")
    p_compare.add_argument("--experiments", nargs="+", required=True, help="name=path pairs, e.g. Base=outputs/base SFT=outputs/sft")
    p_compare.add_argument("--output", default="comparison.png")

    p_rounds = sub.add_parser("rounds", help="Plot metrics across co-evolution rounds.")
    p_rounds.add_argument("--output-root", required=True)
    p_rounds.add_argument("--num-rounds", type=int, default=3)
    p_rounds.add_argument("--output", default="round_evolution.png")

    p_errors = sub.add_parser("errors", help="Plot error code distribution.")
    p_errors.add_argument("--experiments", nargs="+", required=True, help="name=path pairs")
    p_errors.add_argument("--output", default="error_distribution.png")

    p_reward = sub.add_parser("reward", help="Plot reward curves.")
    p_reward.add_argument("--experiments", nargs="+", required=True, help="name=path pairs")
    p_reward.add_argument("--output", default="reward_curve.png")

    p_wm = sub.add_parser("wm", help="Plot world model training curves.")
    p_wm.add_argument("--wm-dir", required=True)
    p_wm.add_argument("--output", default="wm_training.png")

    p_policy = sub.add_parser("policy", help="Plot policy training curves.")
    p_policy.add_argument("--policy-dir", required=True)
    p_policy.add_argument("--output", default="policy_training.png")

    p_demo = sub.add_parser("demo", help="Generate demo data and produce all plots.")
    p_demo.add_argument("--output-dir", default="demo_outputs")
    p_demo.add_argument("--num-episodes", type=int, default=30)

    args = parser.parse_args()

    if args.command == "compare":
        exp_dict = _parse_name_path_pairs(args.experiments)
        plot_experiment_comparison(exp_dict, output_path=args.output, show=False)

    elif args.command == "rounds":
        plot_round_evolution(args.output_root, args.num_rounds, output_path=args.output, show=False)

    elif args.command == "errors":
        exp_dict = _parse_name_path_pairs(args.experiments)
        plot_error_distribution(exp_dict, output_path=args.output, show=False)

    elif args.command == "reward":
        exp_dict = _parse_name_path_pairs(args.experiments)
        plot_reward_curve(exp_dict, output_path=args.output, show=False)

    elif args.command == "wm":
        plot_wm_training_curves(args.wm_dir, output_path=args.output, show=False)

    elif args.command == "policy":
        plot_policy_training_curves(args.policy_dir, output_path=args.output, show=False)

    elif args.command == "demo":
        demo_path = generate_demo_data(args.output_dir, num_episodes=args.num_episodes)
        exp_dict = {"Demo": demo_path}
        plot_experiment_comparison(exp_dict, output_path=str(Path(args.output_dir) / "comparison.png"), show=False)
        plot_error_distribution(exp_dict, output_path=str(Path(args.output_dir) / "error_distribution.png"), show=False)
        plot_reward_curve(exp_dict, output_path=str(Path(args.output_dir) / "reward_curve.png"), show=False)
        print(f"\nAll demo plots saved to {args.output_dir}/")

    else:
        parser.print_help()


def _parse_name_path_pairs(pairs: list[str]) -> dict[str, str]:
    result = {}
    for pair in pairs:
        if "=" in pair:
            name, path = pair.split("=", 1)
            result[name] = path
        else:
            result[Path(pair).name] = pair
    return result


if __name__ == "__main__":
    main()
