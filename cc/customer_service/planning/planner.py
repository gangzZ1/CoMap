from __future__ import annotations

import json
import logging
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

logger = logging.getLogger(__name__)


@dataclass
class PlanningResult:
    candidates: list[ActionCandidate] = field(default_factory=list)
    ranked_candidates: list[RankedCandidate] = field(default_factory=list)
    selected_action: dict[str, Any] = field(default_factory=dict)
    selected_candidate_id: Optional[str] = None
    baseline_candidate_id: Optional[str] = None
    selection_source: str = "rule_fallback"
    replay_result: Optional[dict[str, Any]] = None
    regeneration_count: int = 0
    snapshot_id: Optional[str] = None
    state_restored: bool = False
    replay_results: list = field(default_factory=list)
    # P0-10: Full gate evidence
    student_predictions: dict[str, Any] = field(default_factory=dict)
    ema_predictions: dict[str, Any] = field(default_factory=dict)
    disagreements: dict[str, Any] = field(default_factory=dict)
    gate_decisions: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        def _serialize(v):
            if hasattr(v, 'to_dict'):
                return v.to_dict()
            if hasattr(v, 'model_dump'):
                return v.model_dump()
            if isinstance(v, dict):
                return {kk: _serialize(vv) for kk, vv in v.items()}
            if isinstance(v, list):
                return [_serialize(vv) for vv in v]
            return v
        return {
            "baseline_candidate_id": self.baseline_candidate_id,
            "ranked_candidates": _serialize(self.ranked_candidates),
            "selected_candidate_id": self.selected_candidate_id,
            "selection_source": self.selection_source,
            "replay_results": _serialize(self.replay_results),
            "state_restored": self.state_restored,
            "regeneration_count": self.regeneration_count,
            "snapshot_id": self.snapshot_id,
            "student_predictions": _serialize(self.student_predictions),
            "ema_predictions": _serialize(self.ema_predictions),
            "disagreements": _serialize(self.disagreements),
            "gate_decisions": _serialize(self.gate_decisions),
        }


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
        self.tool_schemas = tool_schemas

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
        tool_verifier=None,
        sop_verifier=None,
        goal_conditions=None,
    ) -> PlanningResult:
        if not self.use_planning and not self.use_gate:
            return PlanningResult(selection_source="single_action")

        regeneration_count = 0
        all_candidates: list[ActionCandidate] = []

        for attempt in range(1 + self.max_regeneration_attempts):
            candidates = self._generate_candidates(policy_model, policy_tokenizer, state)

            candidates = self._pre_check_filter(
                candidates, state, tool_verifier, sop_verifier,
            )

            all_candidates.extend(candidates)

            if not candidates and attempt < self.max_regeneration_attempts:
                regeneration_count += 1
                continue
            elif not candidates:
                break

            if self.use_gate and ema_teacher is None and student_world_model is not None:
                raise ValueError(
                    "use_disagreement_gate is enabled but ema_teacher is None. "
                    "Cannot apply disagreement gate without an EMA teacher."
                )

            ranked = self._predict_gate_rank(
                candidates, student_world_model, ema_teacher, world_model_tokenizer, state,
            )

            # P0-10: Extract gate evidence from ranked candidates
            student_preds = {r.candidate.candidate_id: r.student_prediction for r in ranked if r.student_prediction is not None}
            ema_preds = {r.candidate.candidate_id: r.ema_prediction for r in ranked if r.ema_prediction is not None}
            disag_map = {r.candidate.candidate_id: r.disagreement for r in ranked if r.disagreement is not None}
            gate_map = {r.candidate.candidate_id: r.gate_decision for r in ranked if r.gate_decision is not None}
            baseline_cid = next((c.candidate_id for c in all_candidates if c.is_policy_draft and c.parse_valid), None)

            def _make_result(**overrides):
                kwargs = {
                    "candidates": all_candidates,
                    "ranked_candidates": ranked,
                    "regeneration_count": regeneration_count,
                    "snapshot_id": snapshot.state_hash if snapshot else None,
                    "baseline_candidate_id": baseline_cid,
                    "student_predictions": student_preds,
                    "ema_predictions": ema_preds,
                    "disagreements": disag_map,
                    "gate_decisions": gate_map,
                }
                kwargs.update(overrides)
                return PlanningResult(**kwargs)

            accept_candidates = [r for r in ranked if r.gate_decision == "accept_prediction" and r.candidate.parse_valid]
            replay_candidates = [r for r in ranked if r.gate_decision == "require_replay" and r.candidate.parse_valid]

            if accept_candidates:
                best = accept_candidates[0]
                return _make_result(
                    selected_action=best.candidate.action if best.candidate and best.candidate.action else {},
                    selected_candidate_id=best.candidate.candidate_id if best.candidate else None,
                    selection_source="low_disagreement_accept",
                )

            if replay_candidates and snapshot is not None and env is not None:
                policy_draft = next(
                    (c.action for c in all_candidates if c.is_policy_draft and c.parse_valid),
                    None,
                )
                replayed = self._replay_candidates(
                    replay_candidates, snapshot, env, user_simulator,
                    tool_verifier, sop_verifier, goal_conditions, state,
                    policy_draft=policy_draft,
                )
                if replayed is not None:
                    best_rc, replay_result = replayed
                    snapshot.restore(env, user_simulator)
                    return _make_result(
                        selected_action=best_rc.candidate.action if best_rc.candidate and best_rc.candidate.action else {},
                        selected_candidate_id=best_rc.candidate.candidate_id if best_rc.candidate else None,
                        selection_source="replay_verified",
                        replay_result=replay_result,
                        state_restored=True,
                        replay_results=[replay_result],
                    )
                snapshot.restore(env, user_simulator)

            if attempt < self.max_regeneration_attempts:
                regeneration_count += 1
                continue
            else:
                break

        return PlanningResult(
            candidates=all_candidates,
            ranked_candidates=[],
            selected_action=self._safe_fallback_action(state),
            selection_source="safe_fallback",
            regeneration_count=regeneration_count,
            snapshot_id=snapshot.state_hash if snapshot else None,
        )

    def _pre_check_filter(
        self,
        candidates: list[ActionCandidate],
        state: dict[str, Any],
        tool_verifier=None,
        sop_verifier=None,
    ) -> list[ActionCandidate]:
        from customer_service.schemas import parse_agent_action, BusinessState

        filtered = []
        for c in candidates:
            if not c.parse_valid:
                continue

            action_dict = c.action
            raw = json.dumps(action_dict)
            action, parse_error = parse_agent_action(raw)
            if parse_error:
                continue

            if action.tool_call is not None:
                tool_name = action.tool_call.name
                if tool_name not in self.tool_schemas:
                    continue

                schema = self.tool_schemas[tool_name]
                required_params = schema.get("required", [])
                all_missing = [
                    p for p in required_params
                    if p not in (action.tool_call.arguments or {})
                ]
                if all_missing:
                    continue

                if tool_verifier is not None:
                    visible_state = state.get("visible_business_state", {})
                    if isinstance(visible_state, dict):
                        vis_bs = BusinessState(**visible_state)
                    else:
                        vis_bs = visible_state
                    tool_ver_result = tool_verifier.verify(action, visible_business_state=vis_bs)
                    if not tool_ver_result.passed:
                        continue

                if sop_verifier is not None:
                    bs_dict = state.get("visible_business_state") or state.get("belief_state", {})
                    if isinstance(bs_dict, dict):
                        try:
                            bs = BusinessState(**bs_dict)
                        except Exception:
                            bs = BusinessState()
                    else:
                        bs = BusinessState()
                    sop_ver_result = sop_verifier.verify(action, business_state=bs)
                    if not sop_ver_result.passed:
                        continue

            filtered.append(c)

        # P0-08: Never reintroduce invalid candidates. If all are invalid,
        # return empty list — caller must regenerate or fallback.
        return filtered

    def _replay_candidates(
        self,
        replay_candidates: list[RankedCandidate],
        snapshot,
        env,
        user_simulator,
        tool_verifier,
        sop_verifier,
        goal_conditions,
        state: dict[str, Any],
        policy_draft: Optional[dict[str, Any]] = None,
    ):
        from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot

        customer_id = state.get("customer_id", "")
        task_id = snapshot.task_id if hasattr(snapshot, "task_id") else ""

        # P0-09: Use real policy draft as baseline, never noop
        baseline_action = None
        if policy_draft:
            baseline_action = policy_draft
        elif replay_candidates:
            # Fallback: use first replay candidate as baseline for comparison
            baseline_action = replay_candidates[0].candidate.action

        if not baseline_action:
            logger.warning("No baseline action for replay comparison")
            return None

        for rc in replay_candidates:
            if not rc.candidate.action:
                continue
            correction_action = rc.candidate.action
            if correction_action == baseline_action:
                continue

            try:
                replay_result = compare_actions_from_same_snapshot(
                    snapshot=snapshot,
                    original_action=baseline_action,
                    correction_action=correction_action,
                    env=env,
                    user_simulator=user_simulator,
                    tool_verifier=tool_verifier,
                    sop_verifier=sop_verifier,
                    goal_conditions=goal_conditions,
                    task_id=task_id,
                    customer_id=customer_id,
                    tool_schemas=self.tool_schemas,
                )
            except Exception as e:
                logger.warning("Replay comparison failed for candidate %s: %s", rc.candidate.candidate_id, e)
                snapshot.restore(env, user_simulator)
                continue

            if replay_result.correction_valid:
                return rc, replay_result.to_dict()

        return None

    @staticmethod
    def _safe_fallback_action(state: dict[str, Any]) -> dict[str, Any]:
        return {
            "strategy": "clarify",
            "tool_call": None,
            "response": "I need more information to proceed. Could you please clarify your request?",
        }

    def _generate_candidates(self, policy_model, policy_tokenizer, state):
        if not self.use_planning:
            return []
        return self.generator.generate(
            policy_model, policy_tokenizer, state,
            num_candidates=self.num_candidates,
            state=state,  # P0-08: pass state explicitly for rule-based candidate slot filling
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
