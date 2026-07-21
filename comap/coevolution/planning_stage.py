from __future__ import annotations

from typing import Any

from customer_service.planning.candidate_generator import CandidateGenerator
from world_model.disagreement import compute_disagreement, apply_confidence_gate, predict_student_and_ema


def generate_and_gate_candidates(
    *,
    world_model,
    tokenizer,
    ema_teacher,
    records: list[dict],
    config: dict,
    **kwargs,
) -> tuple[list[dict], list[dict]]:
    planning_cfg = config.get("planning", {})
    gate_cfg = config.get("uncertainty_gate", {})
    high_risk_tools = config.get("replay", {}).get("high_risk_tools", ["cancel_order", "issue_refund"])

    generator = CandidateGenerator(
        num_candidates=planning_cfg.get("num_candidates", 4),
        temperature=planning_cfg.get("temperature", 0.7),
        top_p=planning_cfg.get("top_p", 0.9),
    )

    gate_records: list[dict] = []
    candidate_records: list[dict] = []

    tool_schemas = config.get("tools", {})

    for record in records:
        action = record.get("agent_action", {})
        if not action:
            continue

        state = {
            "goal": record.get("goal", ""),
            "dialogue_history": record.get("dialogue_history", []),
            "visible_business_state": record.get("agent_visible_business_state") or record.get("business_state_before", {}),
            "belief_state": record.get("belief_state_before", {}),
            "available_tools": tool_schemas,
        }

        if ema_teacher is not None:
            student_pred, ema_pred = predict_student_and_ema(
                world_model, tokenizer, state, action, ema_teacher=ema_teacher,
            )
            weights = gate_cfg.get("weights", {})
            disagreement = compute_disagreement(student_pred, ema_pred, weights=weights)
            gate = apply_confidence_gate(
                disagreement,
                low_threshold=gate_cfg.get("low_threshold", 0.15),
                high_threshold=gate_cfg.get("high_threshold", 0.35),
                student_prediction=student_pred,
                ema_prediction=ema_pred,
                action=action,
                high_risk_tools=high_risk_tools,
            )
            gate_records.append({
                "task_id": record.get("task_id", ""),
                "step_id": record.get("step_id", 0),
                **gate.to_dict(),
            })

        if config.get("features", {}).get("use_multi_candidate", False):
            candidates = generator.generate(world_model, tokenizer, state, num_candidates=planning_cfg.get("num_candidates", 4))
            for c in candidates:
                candidate_records.append({
                    "task_id": record.get("task_id", ""),
                    "step_id": record.get("step_id", 0),
                    "candidate_id": c.candidate_id,
                    "action": c.action,
                    "generation_score": c.generation_score,
                    "parse_valid": c.parse_valid,
                    "source": c.source,
                })

    return gate_records, candidate_records
