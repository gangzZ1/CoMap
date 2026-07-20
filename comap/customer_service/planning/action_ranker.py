from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Optional

from customer_service.planning.candidate_generator import ActionCandidate
from world_model.disagreement import WorldModelPrediction, DisagreementComponents, GateDecision


@dataclass
class RankedCandidate:
    candidate: ActionCandidate
    score: float
    gate_decision: str
    disagreement: Optional[DisagreementComponents] = None
    student_prediction: Optional[WorldModelPrediction] = None
    ema_prediction: Optional[WorldModelPrediction] = None

    def to_dict(self) -> dict[str, Any]:
        d = {
            "candidate_id": self.candidate.candidate_id,
            "action": self.candidate.action,
            "score": self.score,
            "gate_decision": self.gate_decision,
            "source": self.candidate.source,
        }
        if self.disagreement is not None:
            d["disagreement_components"] = self.disagreement.to_dict()
            d["total_disagreement"] = self.disagreement.total_disagreement
        if self.student_prediction is not None:
            d["student_prediction"] = self.student_prediction.to_dict()
        if self.ema_prediction is not None:
            d["ema_prediction"] = self.ema_prediction.to_dict()
        return d


def rank_candidates(
    candidates: list[ActionCandidate],
    *,
    student_predictions: Optional[dict[str, WorldModelPrediction]] = None,
    ema_predictions: Optional[dict[str, WorldModelPrediction]] = None,
    disagreements: Optional[dict[str, DisagreementComponents]] = None,
    gate_decisions: Optional[dict[str, GateDecision]] = None,
    sop_risk_scores: Optional[dict[str, float]] = None,
    score_weights: Optional[dict[str, float]] = None,
) -> list[RankedCandidate]:
    if score_weights is None:
        score_weights = {
            "success_probability": 1.0,
            "goal_progress": 0.8,
            "business_risk": 1.2,
            "disagreement": 0.8,
            "sop_risk": 1.5,
        }

    student_predictions = student_predictions or {}
    ema_predictions = ema_predictions or {}
    disagreements = disagreements or {}
    gate_decisions = gate_decisions or {}
    sop_risk_scores = sop_risk_scores or {}

    ranked = []
    for c in candidates:
        cid = c.candidate_id

        if not c.parse_valid:
            ranked.append(RankedCandidate(
                candidate=c, score=-100.0, gate_decision="reject_invalid_json",
            ))
            continue

        tool_call = c.action.get("tool_call")
        if tool_call and not tool_call.get("name"):
            ranked.append(RankedCandidate(
                candidate=c, score=-100.0, gate_decision="reject_invalid_tool",
            ))
            continue

        student_pred = student_predictions.get(cid)
        ema_pred = ema_predictions.get(cid)
        disagreement = disagreements.get(cid)
        gate = gate_decisions.get(cid)

        predicted_success = student_pred.tool_success_probability if student_pred else 0.5
        predicted_goal = student_pred.goal_progress if student_pred else 0.0
        business_risk = student_pred.business_risk if student_pred else 0.0
        disagreement_val = disagreement.total_disagreement if disagreement else 0.0
        sop_risk = sop_risk_scores.get(cid, 0.0)

        ws = score_weights.get("success_probability", 1.0)
        wp = score_weights.get("goal_progress", 0.8)
        wr = score_weights.get("business_risk", 1.2)
        wu = score_weights.get("disagreement", 0.8)
        wv = score_weights.get("sop_risk", 1.5)

        score = (
            ws * predicted_success
            + wp * predicted_goal
            - wr * business_risk
            - wu * disagreement_val
            - wv * sop_risk
        )

        gate_decision = gate.decision if gate else "accept_prediction"

        ranked.append(RankedCandidate(
            candidate=c,
            score=score,
            gate_decision=gate_decision,
            disagreement=disagreement,
            student_prediction=student_pred,
            ema_prediction=ema_pred,
        ))

    ranked.sort(key=lambda r: r.score, reverse=True)

    accept = [r for r in ranked if r.gate_decision == "accept_prediction"]
    replay = [r for r in ranked if r.gate_decision == "require_replay"]
    reject = [r for r in ranked if r.gate_decision in ("reject_or_regenerate", "reject_invalid_json", "reject_invalid_tool")]

    return accept + replay + reject


def select_best_action(ranked: list[RankedCandidate]) -> Optional[dict[str, Any]]:
    for r in ranked:
        if r.gate_decision == "accept_prediction" and r.candidate.parse_valid:
            return r.candidate.action
    for r in ranked:
        if r.gate_decision == "require_replay" and r.candidate.parse_valid:
            return r.candidate.action
    return {
        "strategy": "safe_clarification",
        "tool_call": None,
        "response": "I need to verify some information before proceeding. Could you please confirm your request?",
    }
