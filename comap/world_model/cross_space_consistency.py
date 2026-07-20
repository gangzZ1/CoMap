from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CONSISTENCY_RULES = [
    {
        "name": "identity_verified_no_missing_identity",
        "check": lambda business, belief: (
            business.get("identity_verified") is True
            and "identity_verification" in belief.get("missing_slots", [])
        ),
        "message": "Business shows identity_verified=True but belief still marks identity_verification as missing",
    },
    {
        "name": "refunded_no_pending_refund",
        "check": lambda business, belief: (
            business.get("refund_status") == "issued"
            and any("refund" in str(i).lower() for i in belief.get("unresolved_issues", []))
        ),
        "message": "Refund issued but belief still has pending refund issue",
    },
    {
        "name": "known_order_no_provide_order",
        "check": lambda belief, next_act: (
            "order_id" in belief.get("known_slots", {})
            and next_act == "provide_order_id"
        ),
        "message": "order_id already known but predicting user will provide it again",
    },
    {
        "name": "cancel_success_business_consistent",
        "check": lambda pred_tool_success, pred_delta, tool_name: (
            tool_name == "cancel_order"
            and pred_tool_success
            and pred_delta.get("order_status") != "cancelled"
        ),
        "message": "Predicted cancel success but business delta doesn't show cancelled",
    },
    {
        "name": "tool_fail_no_success_delta",
        "check": lambda pred_tool_success, pred_delta, tool_name: (
            not pred_tool_success
            and len(pred_delta) > 0
            and tool_name in ("cancel_order", "issue_refund")
        ),
        "message": "Predicted tool failure but business delta has changes from that tool",
    },
]


def check_cross_space_consistency(
    *,
    business_state: dict[str, Any],
    belief_state: dict[str, Any],
    prediction: dict[str, Any],
) -> list[str]:
    violations = []

    pred_tool_success = prediction.get("tool_success_probability", 0.5) > 0.5
    pred_delta = prediction.get("business_state_delta", {})
    pred_belief = prediction.get("belief_transition", {})
    pred_next_act = prediction.get("next_user_act", "")
    tool_name = (prediction.get("candidate_action") or {}).get("tool_call", {}).get("name", "")

    if (
        business_state.get("identity_verified") is True
        and "identity_verification" in belief_state.get("missing_slots", [])
    ):
        violations.append(CONSISTENCY_RULES[0]["message"])

    if (
        business_state.get("refund_status") == "issued"
        and any("refund" in str(i).lower() for i in belief_state.get("unresolved_issues", []))
    ):
        violations.append(CONSISTENCY_RULES[1]["message"])

    if "order_id" in belief_state.get("known_slots", {}) and pred_next_act == "provide_order_id":
        violations.append(CONSISTENCY_RULES[2]["message"])

    if tool_name == "cancel_order" and pred_tool_success and pred_delta.get("order_status") != "cancelled":
        violations.append(CONSISTENCY_RULES[3]["message"])

    if not pred_tool_success and len(pred_delta) > 0 and tool_name in ("cancel_order", "issue_refund"):
        violations.append(CONSISTENCY_RULES[4]["message"])

    return violations


def compute_consistency_loss(
    *,
    business_state: dict[str, Any],
    belief_state: dict[str, Any],
    prediction: dict[str, Any],
) -> float:
    violations = check_cross_space_consistency(
        business_state=business_state,
        belief_state=belief_state,
        prediction=prediction,
    )
    return float(len(violations))
