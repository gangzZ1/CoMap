from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Optional


@dataclass
class WorldModelPrediction:
    tool_success_probability: float = 0.5
    business_state_delta: dict[str, Any] = None
    belief_transition: dict[str, Any] = None
    next_user_act: str = "unknown"
    goal_progress: float = 0.0
    terminal_success_probability: float = 0.0
    business_risk: float = 0.0

    def __post_init__(self):
        if self.business_state_delta is None:
            self.business_state_delta = {}
        if self.belief_transition is None:
            self.belief_transition = {}

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DisagreementComponents:
    tool_disagreement: float = 0.0
    business_disagreement: float = 0.0
    belief_disagreement: float = 0.0
    next_act_disagreement: float = 0.0
    goal_disagreement: float = 0.0
    total_disagreement: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GateDecision:
    decision: str
    disagreement: DisagreementComponents
    student_prediction: Optional[dict[str, Any]] = None
    ema_prediction: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "decision": self.decision,
            "disagreement_components": self.disagreement.to_dict(),
            "total_disagreement": self.disagreement.total_disagreement,
            "gate_decision": self.decision,
            "student_prediction": self.student_prediction,
            "ema_prediction": self.ema_prediction,
        }


def field_mismatch_rate(dict_a: dict[str, Any], dict_b: dict[str, Any]) -> float:
    all_keys = set(dict_a.keys()) | set(dict_b.keys())
    if not all_keys:
        return 0.0
    mismatches = 0
    for k in all_keys:
        if dict_a.get(k) != dict_b.get(k):
            mismatches += 1
    return mismatches / len(all_keys)


def compute_disagreement(
    student: WorldModelPrediction,
    ema: WorldModelPrediction,
    *,
    weights: Optional[dict[str, float]] = None,
) -> DisagreementComponents:
    if weights is None:
        weights = {
            "tool": 0.20,
            "business": 0.30,
            "belief": 0.20,
            "next_user_act": 0.10,
            "goal_progress": 0.20,
        }

    tool_dis = abs(student.tool_success_probability - ema.tool_success_probability)
    business_dis = field_mismatch_rate(student.business_state_delta, ema.business_state_delta)
    belief_dis = field_mismatch_rate(student.belief_transition, ema.belief_transition)
    next_act_dis = float(student.next_user_act != ema.next_user_act)
    goal_dis = abs(student.goal_progress - ema.goal_progress)

    total = (
        weights.get("tool", 0.2) * tool_dis
        + weights.get("business", 0.3) * business_dis
        + weights.get("belief", 0.2) * belief_dis
        + weights.get("next_user_act", 0.1) * next_act_dis
        + weights.get("goal_progress", 0.2) * goal_dis
    )

    return DisagreementComponents(
        tool_disagreement=tool_dis,
        business_disagreement=business_dis,
        belief_disagreement=belief_dis,
        next_act_disagreement=next_act_dis,
        goal_disagreement=goal_dis,
        total_disagreement=total,
    )


def apply_confidence_gate(
    disagreement: DisagreementComponents,
    *,
    low_threshold: float = 0.15,
    high_threshold: float = 0.35,
    student_prediction: Optional[WorldModelPrediction] = None,
    ema_prediction: Optional[WorldModelPrediction] = None,
    action: Optional[dict[str, Any]] = None,
    high_risk_tools: Optional[list[str]] = None,
) -> GateDecision:
    if high_risk_tools is None:
        high_risk_tools = ["cancel_order", "issue_refund"]

    tool_name = ""
    if action and action.get("tool_call"):
        tool_name = action["tool_call"].get("name", "")

    is_high_risk = tool_name in high_risk_tools

    if disagreement.total_disagreement <= low_threshold and not is_high_risk:
        decision = "accept_prediction"
    elif disagreement.total_disagreement <= high_threshold or is_high_risk:
        decision = "require_replay"
    else:
        decision = "reject_or_regenerate"

    return GateDecision(
        decision=decision,
        disagreement=disagreement,
        student_prediction=student_prediction.to_dict() if student_prediction else None,
        ema_prediction=ema_prediction.to_dict() if ema_prediction else None,
    )


def predict_student_and_ema(
    world_model,
    tokenizer,
    state: dict[str, Any],
    candidate_action: dict[str, Any],
    *,
    ema_teacher=None,
) -> tuple[WorldModelPrediction, WorldModelPrediction]:
    from world_model.customer_service_inference import world_model_predict
    from world_model.ema import LoRAEMATeacher

    student_result = world_model_predict(
        world_model, tokenizer,
        goal=state.get("goal", ""),
        dialogue_history=state.get("dialogue_history", []),
        visible_business_state=state.get("visible_business_state", {}),
        belief_state=state.get("belief_state", {}),
        candidate_action=candidate_action,
        available_tools=state.get("available_tools", {}),
        max_new_tokens=256,
        temperature=0.0,
    )

    student_pred = _inference_to_prediction(student_result)

    ema_pred = WorldModelPrediction()
    if ema_teacher is not None:
        if isinstance(ema_teacher, LoRAEMATeacher):
            ema_teacher._apply_ema_state()
            try:
                ema_result = world_model_predict(
                    world_model, tokenizer,
                    goal=state.get("goal", ""),
                    dialogue_history=state.get("dialogue_history", []),
                    visible_business_state=state.get("visible_business_state", {}),
                    belief_state=state.get("belief_state", {}),
                    candidate_action=candidate_action,
                    available_tools=state.get("available_tools", {}),
                    max_new_tokens=256,
                    temperature=0.0,
                )
                ema_pred = _inference_to_prediction(ema_result)
            finally:
                ema_teacher._apply_student_state()
        else:
            ema_result = world_model_predict(
                ema_teacher, tokenizer,
                goal=state.get("goal", ""),
                dialogue_history=state.get("dialogue_history", []),
                visible_business_state=state.get("visible_business_state", {}),
                belief_state=state.get("belief_state", {}),
                candidate_action=candidate_action,
                available_tools=state.get("available_tools", {}),
                max_new_tokens=256,
                temperature=0.0,
            )
            ema_pred = _inference_to_prediction(ema_result)

    return student_pred, ema_pred


def _inference_to_prediction(inference_result) -> WorldModelPrediction:
    if inference_result.prediction is not None:
        p = inference_result.prediction
        return WorldModelPrediction(
            tool_success_probability=float(p.tool_success) if hasattr(p, "tool_success") else 0.5,
            business_state_delta=p.business_delta if hasattr(p, "business_delta") else {},
            belief_transition=p.belief_transition if hasattr(p, "belief_transition") else {},
            next_user_act=p.next_user_act if hasattr(p, "next_user_act") else "unknown",
            goal_progress=float(p.goal_progress) if hasattr(p, "goal_progress") else 0.0,
            terminal_success_probability=float(p.terminal_success_probability) if hasattr(p, "terminal_success_probability") else 0.0,
            business_risk=float(p.business_risk) if hasattr(p, "business_risk") else 0.0,
        )
    return WorldModelPrediction()
