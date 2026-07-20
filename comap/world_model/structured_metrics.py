from __future__ import annotations

import json
from typing import Any, Optional


def compute_json_valid_rate(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    if total == 0:
        return {"json_valid_rate": 0.0, "num_total": 0, "num_valid": 0}
    valid = sum(1 for r in results if r.get("parse_success", False))
    return {
        "json_valid_rate": valid / total,
        "num_total": total,
        "num_valid": valid,
    }


def compute_tool_success_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    correct = 0
    tp = 0
    fp = 0
    fn = 0
    for r in results:
        pred = r.get("prediction")
        if pred is None:
            continue
        total += 1
        pred_success = pred.get("tool_success", False) if isinstance(pred, dict) else getattr(pred, "tool_success", False)
        true_success = r.get("true_tool_success", False)
        if pred_success == true_success:
            correct += 1
        if pred_success and true_success:
            tp += 1
        if pred_success and not true_success:
            fp += 1
        if not pred_success and true_success:
            fn += 1
    accuracy = correct / max(total, 1)
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-9)
    return {
        "tool_success_accuracy": accuracy,
        "tool_success_precision": precision,
        "tool_success_recall": recall,
        "tool_success_f1": f1,
        "num_samples": total,
    }


def compute_business_delta_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    exact_match = 0
    all_fields = 0
    matched_fields = 0
    for r in results:
        pred = r.get("prediction")
        if pred is None:
            continue
        total += 1
        pred_delta = pred.get("business_delta", {}) if isinstance(pred, dict) else getattr(pred, "business_delta", {})
        true_delta = r.get("true_business_delta", {})
        if pred_delta == true_delta:
            exact_match += 1
        all_keys = set(pred_delta.keys()) | set(true_delta.keys())
        all_fields += len(all_keys)
        for k in all_keys:
            if pred_delta.get(k) == true_delta.get(k):
                matched_fields += 1
    return {
        "business_delta_exact_match": exact_match / max(total, 1),
        "business_field_macro_f1": matched_fields / max(all_fields, 1),
        "num_samples": total,
    }


def compute_belief_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    all_fields = 0
    matched_fields = 0
    for r in results:
        pred = r.get("prediction")
        if pred is None:
            continue
        total += 1
        pred_trans = pred.get("belief_transition", {}) if isinstance(pred, dict) else getattr(pred, "belief_transition", {})
        true_trans = r.get("true_belief_transition", {})
        all_keys = set(pred_trans.keys()) | set(true_trans.keys())
        all_fields += len(all_keys)
        for k in all_keys:
            pv = pred_trans.get(k)
            tv = true_trans.get(k)
            if pv == tv:
                matched_fields += 1
            elif isinstance(pv, list) and isinstance(tv, list):
                if set(str(x) for x in pv) == set(str(x) for x in tv):
                    matched_fields += 1
    return {
        "belief_field_macro_f1": matched_fields / max(all_fields, 1),
        "num_samples": total,
    }


def compute_next_user_act_accuracy(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = 0
    correct = 0
    for r in results:
        pred = r.get("prediction")
        if pred is None:
            continue
        total += 1
        pred_act = pred.get("next_user_act", "unknown") if isinstance(pred, dict) else getattr(pred, "next_user_act", "unknown")
        true_act = r.get("true_next_user_act", "unknown")
        if pred_act == true_act:
            correct += 1
    return {
        "next_user_act_accuracy": correct / max(total, 1),
        "num_samples": total,
    }


def compute_all_world_model_metrics(results: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "json_valid_rate_metrics": compute_json_valid_rate(results),
        "tool_success_metrics": compute_tool_success_metrics(results),
        "business_delta_metrics": compute_business_delta_metrics(results),
        "belief_metrics": compute_belief_metrics(results),
        "next_user_act_metrics": compute_next_user_act_accuracy(results),
    }
