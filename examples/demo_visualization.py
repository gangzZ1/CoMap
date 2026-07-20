"""Demo visualization for CoMAP Customer Service Agent.

NOTE: This script generates synthetic/random data for visualization purposes.
The trajectory_source is always 'synthetic_demo'.
Demo figures MUST NOT be used as experimental results.
For real experiments, use `run_co_evolution.py` with actual model rollouts.
"""
from __future__ import annotations

import json
import random
from pathlib import Path


def generate_demo_rollout(num_episodes: int = 5, max_steps: int = 8, seed: int = 0) -> list[dict]:
    rng = random.Random(seed)
    tools = ["query_order", "cancel_order", "check_return_eligibility", "update_order_address", "refund_order"]
    user_acts = ["provide_order_id", "provide_customer_id", "accept_solution", "reject_solution", "ask_refund_timeline"]
    records = []
    for ep in range(num_episodes):
        steps = rng.randint(2, max_steps)
        for step in range(steps):
            done = step == steps - 1
            success = done and rng.random() > 0.3
            records.append({
                "episode_id": f"demo_ep_{ep:03d}",
                "step": step,
                "trajectory_source": "synthetic_demo",
                "agent_action": {"tool_call": rng.choice(tools), "args": {}},
                "tool_verification": {"passed": rng.random() > 0.1},
                "sop_verification": {"passed": rng.random() > 0.15},
                "done": done,
                "success": success,
            })
    return records


def generate_demo_summary(rollout: list[dict]) -> dict:
    total = len(rollout)
    episodes = {}
    for r in rollout:
        eid = r["episode_id"]
        if eid not in episodes:
            episodes[eid] = {"success": False, "steps": 0}
        episodes[eid]["steps"] += 1
        if r.get("done") and r.get("success"):
            episodes[eid]["success"] = True
    n_ep = len(episodes)
    return {
        "trajectory_source": "synthetic_demo",
        "total_steps": total,
        "num_episodes": n_ep,
        "task_success_rate": sum(1 for e in episodes.values() if e["success"]) / max(n_ep, 1),
        "note": "DEMO DATA - not suitable for experimental conclusions",
    }


def main() -> None:
    output_dir = Path("demo_outputs")
    output_dir.mkdir(exist_ok=True)
    rollout = generate_demo_rollout()
    summary = generate_demo_summary(rollout)
    with open(output_dir / "rollout.jsonl", "w", encoding="utf-8") as f:
        for r in rollout:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Demo data written to {output_dir}/ (trajectory_source=synthetic_demo)")
    print("WARNING: Demo figures MUST NOT be used as experimental results.")


if __name__ == "__main__":
    main()
