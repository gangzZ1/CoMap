from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from common import read_json, write_json
from customer_service.policy_metrics import aggregate_round_metrics


def collect_experiment_results(output_dir: str | Path) -> dict[str, Any]:
    output_path = Path(output_dir).expanduser().resolve()
    if not output_path.exists():
        raise FileNotFoundError(f"Output directory not found: {output_path}")

    summary_path = output_path / "summary.json"
    if summary_path.exists():
        return read_json(summary_path)

    base_metrics_path = output_path / "base_metrics.json"
    base_metrics = read_json(base_metrics_path) if base_metrics_path.exists() else {}

    round_metrics: list[dict[str, Any]] = []
    round_id = 0
    while True:
        round_dir = output_path / f"round_{round_id}"
        if not round_dir.exists():
            break
        rm_path = round_dir / "round_metrics.json"
        if rm_path.exists():
            round_metrics.append(read_json(rm_path))
        round_id += 1

    return {
        "base_metrics": base_metrics,
        "rounds": round_metrics,
        "aggregated": aggregate_round_metrics(round_metrics),
        "num_rounds_completed": len(round_metrics),
    }


def format_summary(data: dict[str, Any]) -> str:
    lines: list[str] = []

    base = data.get("base_metrics", {})
    lines.append("=== Base Metrics ===")
    lines.append(f"  Task Success Rate : {base.get('task_success_rate', base.get('success_rate', 'N/A'))}")
    lines.append(f"  JSON Valid Rate   : {base.get('json_valid_rate', 'N/A')}")
    lines.append(f"  Tool Name Accuracy: {base.get('tool_name_accuracy', 'N/A')}")
    lines.append(f"  Avg Steps         : {base.get('avg_steps', 'N/A')}")

    rounds = data.get("rounds", [])
    for rm in rounds:
        rid = rm.get("round_id", "?")
        pm = rm.get("policy_metrics", {})
        cost = rm.get("cost_metrics", {})
        lines.append(f"\n=== Round {rid} ===")
        lines.append(f"  Task Success Rate : {pm.get('task_success_rate', pm.get('success_rate', 'N/A'))}")
        lines.append(f"  JSON Valid Rate   : {pm.get('json_valid_rate', 'N/A')}")
        lines.append(f"  Tool Name Accuracy: {pm.get('tool_name_accuracy', 'N/A')}")
        lines.append(f"  Invalid Tool Rate : {pm.get('invalid_tool_call_rate', 'N/A')}")
        lines.append(f"  SOP Violation Rate: {pm.get('sop_violation_rate', 'N/A')}")
        lines.append(f"  Goal Progress Avg : {pm.get('goal_progress_avg', 'N/A')}")
        lines.append(f"  Avg Steps         : {pm.get('avg_steps', 'N/A')}")
        lines.append(f"  SFT Data          : {rm.get('sft_data_stats', {})}")
        if cost:
            lines.append(f"  WM Train Hours    : {cost.get('wm_training_hours', 0):.3f}")
            lines.append(f"  Policy Train Hours: {cost.get('policy_training_hours', 0):.3f}")
            lines.append(f"  Correction Pass   : {cost.get('correction_replay_pass_rate', 'N/A')}")
        if "wm_metrics" in rm:
            wm = rm["wm_metrics"]
            lines.append(f"  WM JSON Valid Rate: {wm.get('json_valid_rate_metrics', {}).get('json_valid_rate', 'N/A')}")
            lines.append(f"  WM Tool Success F1: {wm.get('tool_success_metrics', {}).get('tool_success_f1', 'N/A')}")
            lines.append(f"  WM Biz Delta EM   : {wm.get('business_delta_metrics', {}).get('business_delta_exact_match', 'N/A')}")

    agg = data.get("aggregated", {})
    if agg.get("improvement"):
        lines.append("\n=== Improvement (First → Last Round) ===")
        for key, vals in agg["improvement"].items():
            lines.append(f"  {key}: {vals.get('first_round', 'N/A'):.3f} → {vals.get('last_round', 'N/A'):.3f} (Δ={vals.get('delta', 0):.3f})")
    if agg.get("wm_forgetting") is not None:
        lines.append(f"  WM Forgetting: {agg['wm_forgetting']:.4f}")

    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate and display co-evolution experiment metrics.")
    parser.add_argument("--output-dir", required=True, help="Path to the co-evolution output directory.")
    parser.add_argument("--save", default=None, help="Save aggregated results to this JSON path.")
    args = parser.parse_args()

    data = collect_experiment_results(args.output_dir)
    report = format_summary(data)
    print(report)

    if args.save:
        write_json(data, args.save)
        print(f"\nAggregated results saved to: {args.save}")


if __name__ == "__main__":
    main()
