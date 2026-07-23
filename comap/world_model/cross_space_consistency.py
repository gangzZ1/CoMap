from __future__ import annotations

from typing import Any


# ============================================================================
# Layer 1: State Consistency — Agent's belief must not contradict DB ground truth
# ============================================================================
# These rules check whether the agent's internal model of the user (Belief)
# is consistent with what the database actually says (Business). An agent
# holding inconsistent beliefs will make wrong decisions.
# ============================================================================

STATE_CONSISTENCY_RULES = [
    # ── identity ──
    {
        "id": "state_identity_verified_vs_missing_slot",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("identity_verified") is True
            and "identity_verification" in bel.get("missing_slots", [])
        ),
        "message": (
            "INCONSISTENT: Business.identity_verified=True but Belief still lists "
            "identity_verification as missing_slot. Agent should recognize the user is verified."
        ),
    },
    # ── order_status vs intent ──
    {
        "id": "state_cancel_on_shipped_order",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("order_status") == "shipped"
            and bel.get("intent") == "cancel_order"
            and bel.get("commitment") in ("accepted", "unknown")
        ),
        "message": (
            "INCONSISTENT: Business.order_status='shipped' but Belief.intent='cancel_order' "
            "and commitment is accepted/unknown. Agent must inform the user that the order "
            "cannot be cancelled (already shipped) and suggest return instead."
        ),
    },
    {
        "id": "state_cancel_on_already_cancelled",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("order_status") == "cancelled"
            and bel.get("intent") == "cancel_order"
        ),
        "message": (
            "INCONSISTENT: Business.order_status='cancelled' but Belief.intent='cancel_order'. "
            "Agent should tell the user the order is already cancelled."
        ),
    },
    {
        "id": "state_query_on_cancelled",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("order_status") == "cancelled"
            and bel.get("intent") == "query_order"
            and "order_status" not in bel.get("known_slots", {})
        ),
        "message": (
            "INCONSISTENT: Business.order_status='cancelled' but Belief.known_slots "
            "lacks order_status. Agent should report the current status to the user."
        ),
    },
    # ── return_eligible vs intent ──
    {
        "id": "state_return_on_ineligible",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("return_eligible") is False
            and bel.get("intent") == "return_order"
            and bel.get("commitment") in ("accepted", "unknown")
        ),
        "message": (
            "INCONSISTENT: Business.return_eligible=False but Belief.intent='return_order' "
            "and commitment is accepted/unknown. Agent must inform the user the item is "
            "not eligible for return."
        ),
    },
    {
        "id": "state_return_eligible_but_not_in_known",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("return_eligible") is True
            and bel.get("intent") == "return_order"
            and "return_eligible" not in bel.get("known_slots", {})
        ),
        "message": (
            "INCONSISTENT: Business.return_eligible=True but Belief.known_slots lacks "
            "return_eligible. Agent should check eligibility and communicate it to the user."
        ),
    },
    # ── refund_status vs belief ──
    {
        "id": "state_refund_issued_but_unresolved",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("refund_status") == "issued"
            and any("refund" in str(i).lower() for i in bel.get("unresolved_issues", []))
        ),
        "message": (
            "INCONSISTENT: Business.refund_status='issued' but Belief.unresolved_issues "
            "still contains refund concerns. Agent should confirm refund completion."
        ),
    },
    {
        "id": "state_refund_issued_but_not_in_known",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("refund_status") == "issued"
            and "refund_status" not in bel.get("known_slots", {})
        ),
        "message": (
            "INCONSISTENT: Business.refund_status='issued' but Belief.known_slots lacks "
            "refund_status. Agent should tell the user the refund is complete."
        ),
    },
    # ── identity_verified vs commitment ──
    {
        "id": "state_unverified_but_accepted",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("identity_verified") is False
            and bel.get("commitment") == "accepted"
        ),
        "message": (
            "INCONSISTENT: Business.identity_verified=False but Belief.commitment='accepted'. "
            "Agent cannot proceed with user-accepted actions without identity verification."
        ),
    },
    # ── payment_status ──
    {
        "id": "state_refunded_but_unresolved_payment",
        "layer": "state",
        "check": lambda bs, bel: (
            bs.get("payment_status") == "refunded"
            and any(
                kw in str(i).lower()
                for i in bel.get("unresolved_issues", [])
                for kw in ("payment", "refund", "money", "charge")
            )
        ),
        "message": (
            "INCONSISTENT: Business.payment_status='refunded' but Belief.unresolved_issues "
            "still contains payment/refund concerns. Agent should confirm payment resolution."
        ),
    },
]


# ============================================================================
# Layer 2: Prediction Coherence — WM's own outputs must be logically compatible
# ============================================================================
# Each rule receives a unified context dict with keys:
#   prediction, tool_name, belief_state
# This avoids fragile per-rule signature dispatch.
# ============================================================================

PREDICTION_COHERENCE_RULES = [
    {
        "id": "pred_cancel_success_requires_cancelled_delta",
        "layer": "prediction",
        "check": lambda ctx: (
            ctx["tool_name"] == "cancel_order"
            and ctx["prediction"].get("tool_success", False) is True
            and ctx["prediction"].get("business_delta", {}).get("order_status") != "cancelled"
        ),
        "message": (
            "INCOHERENT: Predicted cancel_order success but business_delta.order_status "
            "is not 'cancelled'. A successful cancellation must set order_status=cancelled."
        ),
    },
    {
        "id": "pred_tool_fail_but_write_delta",
        "layer": "prediction",
        "check": lambda ctx: (
            ctx["prediction"].get("tool_success", False) is False
            and len(ctx["prediction"].get("business_delta", {})) > 0
            and ctx["tool_name"] in ("cancel_order", "issue_refund")
        ),
        "message": (
            "INCOHERENT: Predicted tool failure but business_delta has changes from "
            "a write tool. If the tool failed, no state change should occur."
        ),
    },
    {
        "id": "pred_issue_refund_success_requires_issued",
        "layer": "prediction",
        "check": lambda ctx: (
            ctx["tool_name"] == "issue_refund"
            and ctx["prediction"].get("tool_success", False) is True
            and ctx["prediction"].get("business_delta", {}).get("refund_status") != "issued"
        ),
        "message": (
            "INCOHERENT: Predicted issue_refund success but business_delta.refund_status "
            "is not 'issued'. A successful refund must set refund_status=issued."
        ),
    },
    {
        "id": "pred_known_slot_not_reprovided",
        "layer": "prediction",
        "check": lambda ctx: (
            "order_id" in ctx["belief_state"].get("known_slots", {})
            and ctx["prediction"].get("next_user_act") == "provide_order_id"
        ),
        "message": (
            "INCOHERENT: Belief.known_slots already contains order_id but WM predicts "
            "next_user_act='provide_order_id'. The user won't provide what they already gave."
        ),
    },
    {
        "id": "pred_verify_success_identity_must_be_known",
        "layer": "prediction",
        "check": lambda ctx: (
            ctx["tool_name"] == "verify_customer"
            and ctx["prediction"].get("tool_success", False) is True
            and "identity_verified" not in ctx["prediction"].get("business_delta", {})
        ),
        "message": (
            "INCOHERENT: Predicted verify_customer success but business_delta lacks "
            "identity_verified. Verification must set identity_verified=True."
        ),
    },
]


# ============================================================================
# Public API
# ============================================================================


def check_state_consistency(
    business_state: dict[str, Any],
    belief_state: dict[str, Any],
) -> list[dict[str, str]]:
    """Check whether the agent's current belief is consistent with DB ground truth.

    Returns a list of violation dicts, each with keys: id, layer, message.
    An empty list means belief and business are fully consistent.
    """
    violations: list[dict[str, str]] = []
    for rule in STATE_CONSISTENCY_RULES:
        try:
            if rule["check"](business_state, belief_state):
                violations.append({
                    "id": rule["id"],
                    "layer": rule["layer"],
                    "message": rule["message"],
                })
        except Exception:
            continue
    return violations


def check_prediction_coherence(
    prediction: dict[str, Any],
    *,
    belief_state: dict[str, Any] | None = None,
    tool_name: str = "",
) -> list[dict[str, str]]:
    """Check whether the WM's predicted fields are internally coherent.

    Returns a list of violation dicts, each with keys: id, layer, message.
    An empty list means the prediction is logically coherent.
    """
    violations: list[dict[str, str]] = []
    ctx = {
        "prediction": prediction,
        "belief_state": belief_state or {},
        "tool_name": tool_name,
    }
    for rule in PREDICTION_COHERENCE_RULES:
        try:
            if rule["check"](ctx):
                violations.append({
                    "id": rule["id"],
                    "layer": rule["layer"],
                    "message": rule["message"],
                })
        except Exception:
            continue
    return violations


def check_cross_space_consistency(
    *,
    business_state: dict[str, Any],
    belief_state: dict[str, Any],
    prediction: dict[str, Any] | None = None,
) -> list[dict[str, str]]:
    """Combined check: state consistency + prediction coherence.

    This is the convenience wrapper that runs both layers.
    """
    violations = check_state_consistency(business_state, belief_state)
    if prediction is not None:
        tool_name = (
            prediction.get("candidate_action", {}).get("tool_call", {}).get("name", "")
            or ""
        )
        violations.extend(
            check_prediction_coherence(
                prediction,
                belief_state=belief_state,
                tool_name=tool_name,
            )
        )
    return violations


def compute_consistency_loss(
    *,
    business_state: dict[str, Any],
    belief_state: dict[str, Any],
    prediction: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute a structured consistency-loss report.

    Returns a dict with violation counts per layer. The 'loss' field is a
    float suitable for logging/verification. To make this differentiable,
    violations would need to be expressed as penalties on the WM's output
    token distributions — a future improvement tracked in IMPLEMENTATION_REPORT.

    Current behavior:
      - Counts violations across both layers
      - Returns float count (for logging, not gradient)
      - When consistency_verification_weight > 0 in structured_losses.py,
        this float is added to L_total but does not produce gradients through
        the WM parameters (it's a detached Python float, not a tensor with grad).
    """
    violations = check_cross_space_consistency(
        business_state=business_state,
        belief_state=belief_state,
        prediction=prediction,
    )
    state_violations = [v for v in violations if v["layer"] == "state"]
    pred_violations = [v for v in violations if v["layer"] == "prediction"]
    return {
        "total_violations": len(violations),
        "state_violations": len(state_violations),
        "prediction_violations": len(pred_violations),
        "state_violation_ids": [v["id"] for v in state_violations],
        "prediction_violation_ids": [v["id"] for v in pred_violations],
        "loss": float(len(violations)),
        "differentiable": False,
    }
