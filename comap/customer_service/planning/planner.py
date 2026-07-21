from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from customer_service.planning.candidate_generator import CandidateGenerator, ActionCandidate
from customer_service.planning.action_ranker import RankedCandidate, rank_candidates, select_best_action
from world_model.disagreement import (
    WorldModelPrediction,
    compute_disagreement,
    apply_confidence_gate,
    predict_student_and_ema,
    DisagreementComponents,
    GateDecision,
)


@dataclass
class PlanningResult:
    candidates: list[ActionCandidate] = field(default_factory=list)
    ranked_candidates: list[RankedCandidate] = field(default_factory=list)
    selected_action: dict[str, Any] = field(default_factory=dict)
    selected_candidate_id: Optional[str] = None
    selection_source: str = "rule_fallback"
    replay_result: Optional[dict[str, Any]] = None
    regeneration_count: int = 0


class VerifiedActionPlanner:
    def __init__(self, *, config: dict[str, Any], tool_schemas: dict[str, Any]):
        planning_cfg = config.get("planning", {})
        gate_cfg = config.get("uncertainty_gate", {})
        replay_cfg = config.get("replay", {})

        self.num_candidates = planning_cfg.get("num_candidates", 4)
        self.temperature = planning_cfg.get("temperature", 0.7)
        self.top_p = planning_cfg.get("top_p", 0.9)
        self.max_regeneration_attempts = planning_cfg.get("max_regeneration_attempts", 2)
        self.gate_weights = gate_cfg.get("weights", {})
        self.low_threshold = gate_cfg.get("low_threshold", 0.15)
        self.high_threshold = gate_cfg.get("high_threshold", 0.35)
        self.high_risk_tools = replay_cfg.get("high_risk_tools", ["cancel_order", "issue_refund"])
        self.score_weights = planning_cfg.get("score_weights", {})
        self.use_planning = config.get("features", {}).get("use_planning", False)
        self.use_gate = config.get("features", {}).get("use_disagreement_gate", False)

        self.generator = CandidateGenerator(
            num_candidates=self.num_candidates,
            temperature=self.temperature,
            top_p=self.top_p,
            max_regeneration_attempts=self.max_regeneration_attempts,
            tool_schemas=tool_schemas,
        )

    def plan(
        self,
        *,
        policy_model,
        policy_tokenizer,
        student_world_model=None,
        ema_teacher=None,
        world_model_tokenizer=None,
        state: dict[str, Any],
        snapshot=None,
        env=None,
        user_simulator=None,
    ) -> PlanningResult:
        if not self.use_planning and not self.use_gate:
            return PlanningResult(selection_source="single_action")

        candidates = self._generate_candidates(policy_model, policy_tokenizer, state)

        ranked = self._predict_gate_rank(
            candidates, student_world_model, ema_teacher, world_model_tokenizer, state,
        )

        selected = select_best_action(ranked)

        if selected is None:
            return PlanningResult(
                candidates=candidates,
                ranked_candidates=ranked,
                selected_action={"strategy": "clarify", "tool_call": None, "response": "I need more information to proceed."},
                selection_source="safe_fallback",
                regeneration_count=0,
            )

        return PlanningResult(
            candidates=candidates,
            ranked_candidates=ranked,
            selected_action=selected.candidate.action if selected.candidate and selected.candidate.action else {},
            selected_candidate_id=selected.candidate.candidate_id if selected.candidate else None,
            selection_source=selected.gate_decision,
            regeneration_count=0,
        )

    def _generate_candidates(self, policy_model, policy_tokenizer, state):
        if not self.use_planning:
            return []
        return self.generator.generate(
            policy_model, policy_tokenizer, state,
            num_candidates=self.num_candidates,
        )

    def _predict_gate_rank(self, candidates, wm, ema, wm_tokenizer, state):
        if not candidates:
            return []

        if not self.use_gate or wm is None:
            return rank_candidates(candidates, score_weights=self.score_weights)

        student_predictions = {}
        ema_predictions = {}
        disagreements = {}
        gate_decisions = {}

        for cand in candidates:
            if not cand.parse_valid:
                continue

            student_pred = WorldModelPrediction()
            ema_pred = WorldModelPrediction()

            if ema is not None and wm_tokenizer is not None:
                student_pred, ema_pred = predict_student_and_ema(
                    wm, wm_tokenizer, state, cand.action or {}, ema_teacher=ema,
                )
                disagreements[cand.candidate_id] = compute_disagreement(
                    student_pred, ema_pred, weights=self.gate_weights,
                )
                gate = apply_confidence_gate(
                    disagreements[cand.candidate_id],
                    low_threshold=self.low_threshold,
                    high_threshold=self.high_threshold,
                    student_prediction=student_pred,
                    ema_prediction=ema_pred,
                    action=cand.action,
                    high_risk_tools=self.high_risk_tools,
                )
                gate_decisions[cand.candidate_id] = gate
            else:
                disagreements[cand.candidate_id] = DisagreementComponents()
                gate_decisions[cand.candidate_id] = GateDecision(
                    decision="accept_prediction",
                    disagreement=DisagreementComponents(),
                )

            student_predictions[cand.candidate_id] = student_pred
            ema_predictions[cand.candidate_id] = ema_pred

        return rank_candidates(
            candidates,
            student_predictions=student_predictions,
            ema_predictions=ema_predictions,
            disagreements=disagreements,
            gate_decisions=gate_decisions,
            score_weights=self.score_weights,
        )
