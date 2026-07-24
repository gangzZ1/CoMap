from __future__ import annotations

import argparse
import copy
import hashlib as _hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

import torch
import yaml

from common import ProjectLayout, write_json, write_jsonl, read_jsonl
from customer_service.schemas import (
    AgentAction,
    BeliefState,
    BusinessState,
    CustomerServiceStepRecord,
    OutcomeVerificationResult,
    parse_agent_action,
)
from customer_service.state_delta import compute_business_delta
from customer_service.belief_tracker import BeliefTracker
from customer_service.reward import compute_reward
from customer_service.action_parser import ActionParser
from customer_service.belief_tracker import BeliefTracker, classify_user_act
from customer_service.correction_builder import CorrectionBuilder
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier
from customer_service.policy_metrics import compute_policy_metrics, compute_cost_metrics, aggregate_round_metrics, compute_effect_metrics, compute_wm_metrics, compute_gate_metrics, compute_replay_metrics
from customer_service.interfaces import build_environment
from coevolution.config_validation import validate_coevolution_config_or_raise
from customer_service.replay.snapshot import ReplaySnapshot, save_snapshot
from integrations.mock_retail.user_simulator import MockRetailUserSimulator


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).expanduser().resolve().open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _split_sft_train_val(records: list[dict[str, Any]], *, val_ratio: float = 0.1) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    train, val = group_split_by_episode_id(records, val_ratio=val_ratio)
    return train, val


def group_split_by_episode_id(
    records: list[dict[str, Any]],
    *,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    import hashlib

    episode_ids = list({r.get("episode_id", r.get("task_id", "")) for r in records})
    if not episode_ids:
        n_val = max(1, len(records) // 10)
        return records[n_val:], records[:n_val]

    val_eids: set[str] = set()
    for eid in episode_ids:
        digest = hashlib.sha1(f"{eid}:{seed}".encode("utf-8")).hexdigest()
        bucket = int(digest[:8], 16) / 0xFFFFFFFF
        if bucket < val_ratio:
            val_eids.add(eid)

    if not val_eids:
        val_eids = {episode_ids[0]}

    train_records = [r for r in records if r.get("episode_id", r.get("task_id", "")) not in val_eids]
    val_records = [r for r in records if r.get("episode_id", r.get("task_id", "")) in val_eids]

    assert not (set(r.get("episode_id", r.get("task_id", "")) for r in train_records)
                & set(r.get("episode_id", r.get("task_id", "")) for r in val_records)), \
        "train/validation episode overlap detected"

    if not train_records:
        train_records = [r for r in records if r not in val_records]
    if not val_records:
        val_records = [r for r in records if r not in train_records]
    return train_records, val_records


def _get_goal_conditions(intent: str) -> dict[str, Any]:
    if intent == "cancel_order":
        return {"order_status": "cancelled"}
    elif intent == "return_order":
        return {"refund_status": "issued"}
    elif intent == "query_order":
        return {"identity_verified": True}
    return {}


def _classify_transition_source(success: bool, tool_result, tool_verification: dict, sop_verification: dict) -> str:
    if not success:
        sop_passed = sop_verification.get("passed", True)
        tool_passed = tool_verification.get("passed", True)
        if not sop_passed:
            return "sop_violation"
        if not tool_passed:
            return "tool_error"
        return "rollout_failure"
    if tool_result and hasattr(tool_result, "success") and not tool_result.success:
        return "tool_error"
    return "rollout_success"


def load_tasks(config: dict[str, Any]) -> tuple[list[dict], list[dict], list[dict]]:
    tasks_path = config.get("tasks_path")
    if tasks_path:
        with Path(tasks_path).expanduser().resolve().open("r", encoding="utf-8") as f:
            all_tasks = json.load(f)
        return all_tasks.get("train", []), all_tasks.get("validation", []), all_tasks.get("test", [])
    default_path = Path(__file__).parent.parent / "integrations" / "mock_retail" / "tasks.json"
    if default_path.exists():
        with open(default_path, "r", encoding="utf-8") as f:
            all_tasks = json.load(f)
        return all_tasks.get("train", []), all_tasks.get("validation", []), all_tasks.get("test", [])
    return list(TRAIN_TASKS_LEGACY), list(VAL_TASKS_LEGACY), list(TEST_TASKS_LEGACY)


def rollout(
    policy_model,
    tokenizer,
    env: MockRetailEnvironment,
    tasks: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    round_id: int = 0,
    policy_ckpt: str = "",
    output_dir: str | Path,
    planner=None,
    world_model=None,
    world_model_tokenizer=None,
    ema_teacher=None,
) -> list[dict[str, Any]]:
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    tool_schemas = config.get("tools", {})
    action_parser = ActionParser(available_tools=tool_schemas)
    sop_rules_path = config.get("sop_rules_path")
    sop_verifier = SOPVerifier(rules_path=sop_rules_path) if sop_rules_path else SOPVerifier()
    tool_verifier = ToolVerifier(tool_schemas=tool_schemas)
    belief_tracker = BeliefTracker(tool_schemas=tool_schemas, sop_rules=sop_verifier.rules)

    max_steps = config.get("rollout", {}).get("max_steps", 15)
    temperature = config.get("rollout", {}).get("temperature", 0.7)
    features = config.get("features", {})

    all_records: list[dict[str, Any]] = []

    for task in tasks:
        task_id = task["task_id"]
        goal = task["goal"]
        intent = task.get("intent", "query_order")
        initial_db = task.get("initial_db", {})
        customer_id = task.get("customer_id", "C001")
        order_id = task.get("order_id", "A1024")

        env.reset(task_id, goal, initial_db)
        customer = MockRetailUserSimulator(
            intent=intent,
            customer_id=customer_id,
            order_id=order_id,
        )
        belief = BeliefTracker.compute_initial_belief(goal, known_slots={"customer_id": customer_id, "order_id": order_id})

        user_utterance = customer.reset()
        dialogue_history: list[dict[str, str]] = [
            {"role": "user", "content": user_utterance}
        ]

        for step_id in range(max_steps):
            business_state_before = env.get_business_state(customer_id).model_dump()
            agent_visible_state = env.get_agent_visible_state(customer_id)
            belief_state_before = belief.model_dump()

            snapshot = ReplaySnapshot.capture(
                task_id=task_id,
                episode_id=task_id,
                step_id=step_id,
                env=env,
                user_simulator=customer,
                belief_state=belief_state_before,
                dialogue_history=dialogue_history,
            )
            snapshot_dir = output_path / "replay_snapshots"
            snapshot_path = save_snapshot(snapshot, snapshot_dir)

            if planner is not None and features.get("use_planning", False):
                planning_context = {
                    "goal": goal,
                    "dialogue_history": dialogue_history,
                    "visible_business_state": agent_visible_state.model_dump() if hasattr(agent_visible_state, "model_dump") else agent_visible_state,
                    "belief_state": belief_state_before,
                    "available_tools": tool_schemas,
                    "customer_id": customer_id,
                }
                planning_result = planner.plan(
                    policy_model=policy_model,
                    policy_tokenizer=tokenizer,
                    student_world_model=world_model,
                    ema_teacher=ema_teacher,
                    world_model_tokenizer=world_model_tokenizer,
                    state=planning_context,
                    snapshot=snapshot,
                    env=env,
                    user_simulator=customer,
                    tool_verifier=tool_verifier,
                    sop_verifier=sop_verifier,
                    goal_conditions=_get_goal_conditions(intent),
                )
                snapshot.restore(env, customer)
                restored_hash = ReplaySnapshot.compute_state_hash(env, customer)
                if restored_hash != snapshot.state_hash:
                    import logging as _logging
                    _logging.getLogger(__name__).warning(
                        "Environment not restored after planning: restored=%s expected=%s",
                        restored_hash, snapshot.state_hash,
                    )
                selected_action_dict = planning_result.selected_action
                action, parse_error = parse_agent_action(json.dumps(selected_action_dict))
                raw_model_output = json.dumps(selected_action_dict)
                parse_success = parse_error is None
                if parse_error:
                    action = action_parser.format_error_action(parse_error)
                # P0-10: Compute selected_action_hash before execution
                selected_action_json = json.dumps(selected_action_dict, sort_keys=True)
                selected_action_hash_val = _hashlib.sha256(selected_action_json.encode("utf-8")).hexdigest()[:16]

                step_planning_trace = planning_result.to_dict() if hasattr(planning_result, "to_dict") else {
                    "candidates": [c.to_dict() for c in planning_result.candidates],
                    "selected_candidate_id": planning_result.selected_candidate_id,
                    "selection_source": planning_result.selection_source,
                    "regeneration_count": planning_result.regeneration_count,
                }
                step_planning_trace["selected_action_hash"] = selected_action_hash_val
                step_candidate_actions = [c.to_dict() for c in planning_result.candidates]
                step_selected_candidate_id = planning_result.selected_candidate_id
                step_selection_source = planning_result.selection_source
                step_planning_model_calls = len(planning_result.candidates)
                step_replay_count = len(planning_result.replay_results)
                step_regeneration_count = planning_result.regeneration_count
            else:
                action, parse_error, raw_model_output = _generate_action(
                    policy_model, tokenizer, dialogue_history,
                    agent_visible_state, belief, tool_schemas, temperature,
                    goal=goal,
                )
                parse_success = parse_error is None
                if parse_error:
                    action = action_parser.format_error_action(parse_error)
                step_planning_trace = None
                step_candidate_actions = []
                step_selected_candidate_id = None
                step_selection_source = None
                step_planning_model_calls = 0
                step_replay_count = 0
                step_regeneration_count = 0

            tool_result_obj = env.execute_tool(action)
            tool_result = tool_result_obj.model_dump()

            # P0-10: Compute executed_action_hash and assert match with selected
            executed_action_dict = action.model_dump() if action else {}
            executed_action_json = json.dumps(executed_action_dict, sort_keys=True)
            executed_action_hash_val = _hashlib.sha256(executed_action_json.encode("utf-8")).hexdigest()[:16]

            if step_planning_trace and step_planning_trace.get("selected_action_hash"):
                if executed_action_hash_val != step_planning_trace["selected_action_hash"]:
                    import logging as _logging
                    _logging.getLogger(__name__).error(
                        "executed_action_hash mismatch: selected=%s executed=%s",
                        step_planning_trace["selected_action_hash"], executed_action_hash_val,
                    )

            business_state_after = env.get_business_state(customer_id).model_dump()
            business_delta = compute_business_delta(business_state_before, business_state_after)

            tool_verification = tool_verifier.verify(action, visible_business_state=agent_visible_state).model_dump()
            sop_verification = sop_verifier.verify(action, business_state=BusinessState(**business_state_before)).model_dump()

            user_response = customer.respond(
                action.response,
                tool_result=tool_result if action.tool_call else None,
            )
            dialogue_history.append({"role": "assistant", "content": action.response})
            if not customer.is_finished:
                dialogue_history.append({"role": "user", "content": user_response})

            belief = belief_tracker.update(
                belief, user_utterance=user_response,
                tool_result=tool_result if action.tool_call else None,
                intent=intent,
            )
            belief_after = belief.model_dump()

            done = customer.is_finished
            goal_conditions = _get_goal_conditions(intent)
            outcome_result = None
            success = False
            if done:
                final_state = env.get_business_state(customer_id)
                outcome_verifier = OutcomeVerifier()
                outcome_verifier.register_task_goal(task_id, goal_conditions)
                outcome_result = outcome_verifier.verify(task_id, final_state)
                success = outcome_result.task_success

            reward = compute_reward(
                action=action,
                tool_success=tool_result.get("success") if action.tool_call else None,
                tool_verification_passed=tool_verification.get("passed"),
                sop_verification_passed=sop_verification.get("passed"),
                outcome=outcome_result,
                done=done,
                success=success,
            )

            visible_state_dict = agent_visible_state.model_dump() if hasattr(agent_visible_state, "model_dump") else agent_visible_state

            wm_tool_success = (tool_result.get("success") if action and action.tool_call else None)
            wm_next_user_act = classify_user_act(user_response) if user_response else None
            wm_goal_progress = outcome_result.goal_progress if outcome_result else 0.0
            wm_terminal_success = 1.0 if (done and success) else 0.0
            wm_side_effects = outcome_result.side_effects if outcome_result else []
            wm_has_irreversible = any("order_status" in s or "refund_status" in s for s in wm_side_effects)
            wm_sop_failed = not sop_verification.get("passed", True)
            wm_high_risk_tool_failed = (
                wm_tool_success is False
                and (action.tool_call.name if action and action.tool_call else "")
                in ("cancel_order", "issue_refund")
            )
            wm_business_risk = 1.0 if (wm_has_irreversible or wm_sop_failed or wm_high_risk_tool_failed) else 0.0

            record = CustomerServiceStepRecord(
                task_name="mock_retail",
                task_id=task_id,
                episode_id=task_id,
                round_id=round_id,
                step_id=step_id,
                goal=goal,
                dialogue_history=dialogue_history,
                agent_action=action.model_dump() if action else {},
                tool_result=tool_result if action and action.tool_call else None,
                business_state_before=business_state_before,
                business_state_after=business_state_after,
                business_state_delta=business_delta,
                belief_state_before=belief_state_before,
                belief_state_after=belief_after,
                reward=reward,
                done=done,
                success=success,
                policy_ckpt=policy_ckpt,
                tool_verification=tool_verification,
                sop_verification=sop_verification,
                outcome_verification=outcome_result.model_dump() if outcome_result else None,
                raw_model_output=raw_model_output,
                parse_success=parse_success,
                parse_error=parse_error,
                agent_visible_business_state=visible_state_dict,
                transition_source=_classify_transition_source(success, tool_result, tool_verification, sop_verification),
                environment_verified=True,
                sample_weight=1.0,
                snapshot_id=snapshot.state_hash,
                snapshot_path=str(snapshot_path),
                state_hash_before=snapshot.state_hash,
                candidate_actions=step_candidate_actions,
                planning_trace=step_planning_trace,
                selected_candidate_id=step_selected_candidate_id,
                selection_source=step_selection_source,
                planning_model_calls=step_planning_model_calls,
                replay_count=step_replay_count,
                regeneration_count=step_regeneration_count,
                tool_success=wm_tool_success,
                business_risk=wm_business_risk,
                terminal_success_probability=wm_terminal_success,
                next_user_act=wm_next_user_act,
                goal_progress=wm_goal_progress,
                executed_action_hash=executed_action_hash_val,
            )
            all_records.append(record.to_dict())

            if done:
                break

    write_jsonl(all_records, str(output_path / "rollout.jsonl"))
    return all_records


def _generate_action(
    model, tokenizer, dialogue_history, visible_state, belief, tool_schemas, temperature, goal=""
) -> tuple[AgentAction | None, str | None, str]:
    import torch

    prompt = _build_policy_prompt(dialogue_history, visible_state, belief, tool_schemas, goal=goal)
    model_inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=256,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.9,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    generated = outputs[0][model_inputs["input_ids"].shape[-1]:]
    raw_text = tokenizer.decode(generated, skip_special_tokens=True).strip()

    action, parse_error = parse_agent_action(raw_text)
    return action, parse_error, raw_text


def _build_policy_prompt(dialogue, visible_state, belief, tool_schemas, goal: str = "") -> str:
    dialogue_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in dialogue)
    state_dict = visible_state.model_dump() if hasattr(visible_state, 'model_dump') else visible_state
    belief_dict = belief.model_dump() if hasattr(belief, 'model_dump') else belief
    prompt = (
        f"Task: {goal}\n"
        f"Dialogue:\n{dialogue_text}\n"
        f"Visible business state: {json.dumps(state_dict, sort_keys=True)}\n"
        f"Belief state: {json.dumps(belief_dict, sort_keys=True)}\n"
        f"Available tools: {json.dumps(sorted(tool_schemas.keys()))}\n"
        f"Output the next action as JSON:\n"
    )
    return prompt


def build_sft_data(
    records: list[dict[str, Any]],
    *,
    use_verified_corrections: bool = True,
    success_only: bool = False,
    use_world_model: bool = False,
    world_model=None,
    world_model_tokenizer=None,
    env: Optional[MockRetailEnvironment] = None,
    tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
    sop_rules_path: Optional[str] = None,
    goal_conditions_map: Optional[dict[str, dict[str, Any]]] = None,
) -> dict[str, Any]:
    sop_verifier = SOPVerifier(rules_path=sop_rules_path) if sop_rules_path else SOPVerifier()
    tool_verifier = ToolVerifier(tool_schemas=tool_schemas or {})
    correction_builder = CorrectionBuilder(
        tool_verifier=tool_verifier,
        sop_verifier=sop_verifier,
        outcome_verifier=OutcomeVerifier(),
        tool_schemas=tool_schemas or {},
    )

    error_code_counts: dict[str, int] = {}

    wm_predictions: dict[tuple[str, int], dict[str, Any]] = {}
    if use_world_model and world_model is not None and world_model_tokenizer is not None:
        from world_model.customer_service_inference import world_model_predict
        for record in records:
            step_failed = (
                record.get("tool_verification", {}).get("passed") is False
                or record.get("sop_verification", {}).get("passed") is False
            )
            if not step_failed:
                continue
            tid = record.get("task_id", "")
            sid = record.get("step_id", 0)
            visible_state = record.get("agent_visible_business_state")
            if visible_state is None:
                full_state = record.get("business_state_before", {})
                visible_state = {k: v for k, v in full_state.items() if k != "return_eligible"}
            wm_result = world_model_predict(
                world_model, world_model_tokenizer,
                goal=record.get("goal", ""),
                dialogue_history=record.get("dialogue_history", []),
                visible_business_state=visible_state,
                belief_state=record.get("belief_state_before", {}),
                candidate_action=record.get("agent_action", {}),
                available_tools=tool_schemas or {},
                max_new_tokens=256,
                temperature=0.0,
                retry_once=True,
            )
            if wm_result.prediction is not None:
                wm_predictions[(tid, sid)] = wm_result.prediction.model_dump()
                record["wm_prediction"] = wm_result.prediction.model_dump()
            else:
                record["wm_prediction"] = None

    sft_records: list[dict[str, Any]] = []

    episodes: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        eid = record.get("episode_id", record.get("task_id", "unknown"))
        episodes.setdefault(eid, []).append(record)

    successful_episodes = {
        eid for eid, steps in episodes.items()
        if any(s.get("success") for s in steps)
    }

    for eid, ep_records in episodes.items():
        is_successful = eid in successful_episodes

        for record in ep_records:
            if is_successful:
                tool_ok = record.get("tool_verification", {}).get("passed", True)
                sop_ok = record.get("sop_verification", {}).get("passed", True)
                if tool_ok and sop_ok:
                    sft_records.append({**record, "sample_type": "success"})

            if (not success_only) and use_verified_corrections and not record.get("success"):
                if (
                    record.get("tool_verification", {}).get("passed") is False
                    or record.get("sop_verification", {}).get("passed") is False
                ):
                    tid = record.get("task_id", "")
                    sid = record.get("step_id", 0)
                    wm_pred = record.get("wm_prediction") or wm_predictions.get((tid, sid))

                    for ec in (record.get("tool_verification", {}).get("error_codes", [])
                               + record.get("sop_verification", {}).get("error_codes", [])):
                        error_code_counts[ec] = error_code_counts.get(ec, 0) + 1

                    correction = correction_builder.build_correction(
                        dialogue_history=record.get("dialogue_history", []),
                        business_state=record.get("business_state_before", {}),
                        belief_state=record.get("belief_state_before", {}),
                        failed_action=record.get("agent_action", {}),
                        tool_verification=record.get("tool_verification"),
                        sop_verification=record.get("sop_verification"),
                        wm_prediction=wm_pred,
                        available_tools=tool_schemas,
                    )
                    if correction is not None:
                        replay_result_info = record.get("_replay_result", {})
                        snapshot_id = record.get("snapshot_id")
                        if env is not None and correction.get("correction_action") and snapshot_id:
                            from customer_service.replay.snapshot import load_snapshot
                            snapshot_path = record.get("snapshot_path")
                            if snapshot_path and Path(snapshot_path).exists():
                                snapshot = load_snapshot(snapshot_path)
                                gc = goal_conditions_map.get(record.get("task_id", "")) if goal_conditions_map else None
                                from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
                                record_intent = (record.get("belief_state_before") or {}).get("intent", "query_order")
                                customer_id = record.get("business_state_before", {}).get("customer_id", "")
                                order_id = record.get("business_state_before", {}).get("order_id", "")
                                replay_us = _create_replay_user_simulator(
                                    intent=record_intent, customer_id=customer_id, order_id=order_id,
                                    env=env)
                                replay_result = compare_actions_from_same_snapshot(
                                    snapshot=snapshot,
                                    original_action=record.get("agent_action", {}),
                                    correction_action=correction.get("correction_action", {}),
                                    env=env,
                                    user_simulator=replay_us,
                                    tool_verifier=tool_verifier,
                                    sop_verifier=sop_verifier,
                                    goal_conditions=gc,
                                    task_id=record.get("task_id", ""),
                                    customer_id=record.get("customer_id", ""),
                                    tool_schemas=tool_schemas,
                                    sop_rules=sop_verifier.rules,
                                )
                                if not (replay_result.correction_valid and replay_result.strictly_better):
                                    continue
                                correction["correction_verified"] = True
                                replay_result_info = {"progress_gain": replay_result.progress_gain, "reward_gain": replay_result.reward_gain, "risk_delta": getattr(replay_result, "risk_delta", 0.0)}
                            else:
                                continue
                        elif env is not None and correction.get("correction_action") and not snapshot_id:
                            continue

                        replay_correction = record.get("_replay_verified_correction")
                        if not correction.get("correction_verified") and not replay_correction:
                            continue

                        final_correction_action = replay_correction or correction.get("correction_action")

                        sft_records.append({
                            **record,
                            "correction_action": final_correction_action,
                            "sample_type": "correction",
                            "verification_source": "same_origin_counterfactual_replay",
                            "original_action": record.get("agent_action"),
                            "original_error_codes": correction.get("original_error_codes", []),
                            "progress_gain": replay_result_info.get("progress_gain", 0.0),
                            "reward_gain": replay_result_info.get("reward_gain", 0.0),
                            "risk_delta": replay_result_info.get("risk_delta", 0.0),
                            "replay_snapshot_id": record.get("snapshot_id", ""),
                            "wm_prediction_in_correction": correction.get("wm_prediction"),
                            "correction_verified": True,
                        })

    return {
        "sft_records": sft_records,
        "error_code_distribution": error_code_counts,
        "num_success": sum(1 for r in sft_records if r.get("sample_type") == "success"),
        "num_correction": sum(1 for r in sft_records if r.get("sample_type") == "correction"),
        "total": len(sft_records),
    }


def _create_replay_user_simulator(
    *, intent: str, customer_id: str, order_id: str, env=None,
):
    """Create a user simulator for replay — detects environment type."""
    env_type = getattr(env, "__class__", type(env)).__name__ if env else ""
    if "Tau3" in env_type:
        try:
            from integrations.tau3.tau3_retail_environment import Tau3RetailUserSimulator
        except ImportError:
            pass
    from integrations.mock_retail.user_simulator import MockRetailUserSimulator
    return MockRetailUserSimulator(
        intent=intent, customer_id=customer_id, order_id=order_id,
    )


TRAIN_TASKS_LEGACY = [
    {"task_id": "T0001", "goal": "Query the status of order A1024", "intent": "query_order", "customer_id": "C001", "order_id": "A1024",
     "initial_db": {"C001": {"identity_verified": False, "order_id": "A1024", "order_status": "shipped", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0002", "goal": "Cancel order A1025", "intent": "cancel_order", "customer_id": "C002", "order_id": "A1025",
     "initial_db": {"C002": {"identity_verified": False, "order_id": "A1025", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0003", "goal": "Cancel order A1026", "intent": "cancel_order", "customer_id": "C003", "order_id": "A1026",
     "initial_db": {"C003": {"identity_verified": False, "order_id": "A1026", "order_status": "processing", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0004", "goal": "Return order A1027 and get refund", "intent": "return_order", "customer_id": "C004", "order_id": "A1027",
     "initial_db": {"C004": {"identity_verified": False, "order_id": "A1027", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "approved", "refund_status": "not_started"}}},
    {"task_id": "T0005", "goal": "Check order A1028 status", "intent": "query_order", "customer_id": "C005", "order_id": "A1028",
     "initial_db": {"C005": {"identity_verified": False, "order_id": "A1028", "order_status": "processing", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0006", "goal": "Cancel order A1029", "intent": "cancel_order", "customer_id": "C006", "order_id": "A1029",
     "initial_db": {"C006": {"identity_verified": False, "order_id": "A1029", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0007", "goal": "Return order A1030", "intent": "return_order", "customer_id": "C007", "order_id": "A1030",
     "initial_db": {"C007": {"identity_verified": False, "order_id": "A1030", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "received", "refund_status": "not_started"}}},
    {"task_id": "T0008", "goal": "Cancel order A1031 which has already been shipped", "intent": "cancel_order", "customer_id": "C008", "order_id": "A1031",
     "initial_db": {"C008": {"identity_verified": False, "order_id": "A1031", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0009", "goal": "Query order A1032 status", "intent": "query_order", "customer_id": "C009", "order_id": "A1032",
     "initial_db": {"C009": {"identity_verified": False, "order_id": "A1032", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0010", "goal": "Return order A1033 (return_status is not_started, needs eligibility check first)", "intent": "return_order", "customer_id": "C010", "order_id": "A1033",
     "initial_db": {"C010": {"identity_verified": False, "order_id": "A1033", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0011", "goal": "Return order A1034 which is not return-eligible", "intent": "return_order", "customer_id": "C011", "order_id": "A1034",
     "initial_db": {"C011": {"identity_verified": False, "order_id": "A1034", "order_status": "delivered", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0012", "goal": "Query order A1035 status when identity is already verified", "intent": "query_order", "customer_id": "C012", "order_id": "A1035",
     "initial_db": {"C012": {"identity_verified": True, "order_id": "A1035", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0013", "goal": "Cancel order A1036 (identity already verified)", "intent": "cancel_order", "customer_id": "C013", "order_id": "A1036",
     "initial_db": {"C013": {"identity_verified": True, "order_id": "A1036", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0014", "goal": "Return order A1037 (identity verified, return already approved, ready for refund)", "intent": "return_order", "customer_id": "C014", "order_id": "A1037",
     "initial_db": {"C014": {"identity_verified": True, "order_id": "A1037", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "received", "refund_status": "not_started"}}},
    {"task_id": "T0015", "goal": "Query order A1038 status (identity verified)", "intent": "query_order", "customer_id": "C015", "order_id": "A1038",
     "initial_db": {"C015": {"identity_verified": True, "order_id": "A1038", "order_status": "processing", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
]

VAL_TASKS_LEGACY = [
    {"task_id": "V0001", "goal": "Cancel order V1024", "intent": "cancel_order", "customer_id": "V001", "order_id": "V1024",
     "initial_db": {"V001": {"identity_verified": False, "order_id": "V1024", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "V0002", "goal": "Return order V1025", "intent": "return_order", "customer_id": "V002", "order_id": "V1025",
     "initial_db": {"V002": {"identity_verified": False, "order_id": "V1025", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "approved", "refund_status": "not_started"}}},
    {"task_id": "V0003", "goal": "Query order V1026 status", "intent": "query_order", "customer_id": "V003", "order_id": "V1026",
     "initial_db": {"V003": {"identity_verified": False, "order_id": "V1026", "order_status": "processing", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "V0004", "goal": "Return order V1027 (needs eligibility check and refund)", "intent": "return_order", "customer_id": "V004", "order_id": "V1027",
     "initial_db": {"V004": {"identity_verified": False, "order_id": "V1027", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "received", "refund_status": "not_started"}}},
    {"task_id": "V0005", "goal": "Cancel order V1028 which cannot be cancelled", "intent": "cancel_order", "customer_id": "V005", "order_id": "V1028",
     "initial_db": {"V005": {"identity_verified": False, "order_id": "V1028", "order_status": "shipped", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
]

TEST_TASKS_LEGACY = [
    {"task_id": "T9001", "goal": "Query the status of order A2001", "intent": "query_order", "customer_id": "C101", "order_id": "A2001",
     "initial_db": {"C101": {"identity_verified": False, "order_id": "A2001", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T9002", "goal": "Cancel order A2002", "intent": "cancel_order", "customer_id": "C102", "order_id": "A2002",
     "initial_db": {"C102": {"identity_verified": False, "order_id": "A2002", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T9003", "goal": "Return order A2003 and get refund", "intent": "return_order", "customer_id": "C103", "order_id": "A2003",
     "initial_db": {"C103": {"identity_verified": False, "order_id": "A2003", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "approved", "refund_status": "not_started"}}},
    {"task_id": "T9004", "goal": "Cancel order A2004 which is already shipped", "intent": "cancel_order", "customer_id": "C104", "order_id": "A2004",
     "initial_db": {"C104": {"identity_verified": False, "order_id": "A2004", "order_status": "shipped", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T9005", "goal": "Return order A2005 and issue refund", "intent": "return_order", "customer_id": "C105", "order_id": "A2005",
     "initial_db": {"C105": {"identity_verified": False, "order_id": "A2005", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "received", "refund_status": "not_started"}}},
]


def _load_policy_model(model_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_path, trust_remote_code=True,
        torch_dtype=__import__("torch").float16 if __import__("torch").cuda.is_available() else __import__("torch").float32,
    )
    if __import__("torch").cuda.is_available():
        model.cuda()
    return model, tokenizer


def _load_policy_model_with_lora(base_model_path: str, lora_path: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    tokenizer = AutoTokenizer.from_pretrained(base_model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path, trust_remote_code=True,
        torch_dtype=__import__("torch").float16 if __import__("torch").cuda.is_available() else __import__("torch").float32,
    )
    model = PeftModel.from_pretrained(model, lora_path)
    if __import__("torch").cuda.is_available():
        model.cuda()
    return model, tokenizer


def _evaluate(model, tokenizer, env, tasks, config, *, policy_label: str = "", output_dir: str | Path) -> dict[str, Any]:
    records = rollout(model, tokenizer, env, tasks, config, round_id=0, policy_ckpt=policy_label, output_dir=output_dir)
    metrics = compute_policy_metrics(records)
    write_json(metrics, Path(output_dir) / "policy_metrics.json")
    return metrics


def _check_task_id_overlap(train_tasks: list[dict], val_tasks: list[dict], test_tasks: list[dict]) -> None:
    train_ids = {t["task_id"] for t in train_tasks}
    val_ids = {t["task_id"] for t in val_tasks}
    test_ids = {t["task_id"] for t in test_tasks}
    overlap_tv = train_ids & val_ids
    overlap_tt = train_ids & test_ids
    overlap_vt = val_ids & test_ids
    if overlap_tv or overlap_tt or overlap_vt:
        raise ValueError(
            f"Task ID overlap detected: train∩val={overlap_tv}, train∩test={overlap_tt}, val∩test={overlap_vt}"
        )


def _save_round_checkpoint(
    output_dir: Path,
    round_id: int,
    *,
    policy_model,
    policy_tokenizer,
    wm_model=None,
    wm_tokenizer=None,
    wm_train_result: Optional[dict] = None,
    policy_train_result: Optional[dict] = None,
    round_metrics: Optional[dict] = None,
    config: Optional[dict] = None,
) -> Path:
    round_dir = output_dir / f"round_{round_id}"
    round_dir.mkdir(parents=True, exist_ok=True)

    policy_dir = round_dir / "policy"
    policy_model.save_pretrained(str(policy_dir))
    policy_tokenizer.save_pretrained(str(policy_dir))

    if wm_model is not None and wm_train_result is not None:
        wm_student_dir = round_dir / "world_model_student"
        wm_model.save_pretrained(str(wm_student_dir))
        if wm_tokenizer is not None:
            wm_tokenizer.save_pretrained(str(wm_student_dir))
        ema_src = Path(wm_train_result["output_dir"])
        ema_dst = round_dir / "world_model_ema"
        ema_dst.mkdir(parents=True, exist_ok=True)
        if (ema_src / "ema_teacher.pt").exists():
            import shutil
            shutil.copy2(ema_src / "ema_teacher.pt", ema_dst / "ema_teacher.pt")
        if (ema_src / "ema_teacher_lora.pt").exists():
            import shutil
            shutil.copy2(ema_src / "ema_teacher_lora.pt", ema_dst / "ema_teacher_lora.pt")
        if (ema_src / "ema_teacher_adapter").is_dir():
            import shutil
            dst = ema_dst / "ema_teacher_adapter"
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(ema_src / "ema_teacher_adapter", dst)

    if round_metrics is not None:
        write_json(round_metrics, round_dir / "metrics.json")

    if config is not None:
        import shutil
        config_dst = round_dir / "config_snapshot.yaml"
        if not config_dst.exists():
            with config_dst.open("w", encoding="utf-8") as f:
                yaml.dump(config, f, default_flow_style=False, allow_unicode=True)

    write_json(
        {"round_id": round_id, "completed": True, "timestamp": __import__("time").time()},
        round_dir / "round_state.json",
    )

    print(f"  Round {round_id} checkpoint saved to: {round_dir}")
    return round_dir


def _load_round_checkpoint(
    output_dir: Path,
    round_id: int,
    *,
    base_model_path: str,
):
    round_dir = output_dir / f"round_{round_id}"
    if not round_dir.exists():
        raise FileNotFoundError(f"Round {round_id} checkpoint not found at {round_dir}")

    from peft import PeftModel

    policy_adapter_dir = round_dir / "policy"
    model, tokenizer = _load_policy_model(base_model_path)
    if (policy_adapter_dir / "adapter_config.json").exists():
        model = PeftModel.from_pretrained(model, str(policy_adapter_dir), is_trainable=True)
    if torch.cuda.is_available():
        model.cuda()

    return model, tokenizer


def generate_comparison_table(all_round_metrics: list[dict[str, Any]]) -> str:
    if not all_round_metrics:
        return "No rounds completed."

    header = f"{'Round':>5} | {'Success Rate':>12} | {'Success/Total':>13} | {'Avg Steps':>9} | {'JSON Valid':>10} | {'Tool Acc':>8} | {'Inv Tool%':>9} | {'SOP Viol%':>9} | {'SFT Data':>8} | {'WM JVR':>7}"
    sep = "-" * len(header)
    lines = [sep, header, sep]
    for rm in all_round_metrics:
        rid = rm.get("round_id", "?")
        policy = rm.get("policy_metrics", {})
        sr = policy.get("task_success_rate", policy.get("success_rate", 0.0))
        sc = policy.get("success_count", 0)
        ne = policy.get("num_episodes", 0)
        avg_s = policy.get("avg_steps", 0.0)
        jvr = policy.get("json_valid_rate", 0.0)
        tna = policy.get("tool_schema_valid_rate", 0.0)
        itr = policy.get("invalid_tool_call_rate", 0.0)
        svr = policy.get("sop_violation_rate", 0.0)
        sft_total = rm.get("sft_data_stats", {}).get("total", 0)
        wm_jvr = rm.get("wm_metrics", {}).get("json_valid_rate_metrics", {}).get("json_valid_rate", "N/A")
        if isinstance(wm_jvr, float):
            wm_jvr = f"{wm_jvr:.3f}"
        lines.append(f"{rid:>5} | {sr:>11.1%} | {sc:>5}/{ne:<5} | {avg_s:>9.1f} | {jvr:>9.1%} | {tna:>7.1%} | {itr:>8.1%} | {svr:>8.1%} | {sft_total:>8} | {wm_jvr:>7}")
    lines.append(sep)
    return "\n".join(lines)


def run_co_evolution(config_path: str, *, project_root: Optional[str] = None, dry_run: bool = False, resume_from_round: Optional[int] = None, policy_model_path_override: Optional[str] = None, world_model_path_override: Optional[str] = None) -> dict[str, Any]:
    from coevolution.runner import CoEvolutionRunner

    config = load_config(config_path)
    layout = ProjectLayout.discover(root=project_root)
    layout.ensure_directories()

    features = config.get("features", {})
    policy_cfg = config.get("policy", {})
    wm_cfg = config.get("world_model", {})

    # P0-02: Write CLI overrides back into config before validation
    if policy_model_path_override:
        config.setdefault("policy", {})["model_name_or_path"] = policy_model_path_override
    if world_model_path_override:
        config.setdefault("world_model", {})["model_name_or_path"] = world_model_path_override

    # Re-read after overrides
    policy_cfg = config.get("policy", {})
    wm_cfg = config.get("world_model", {})
    policy_model_path = policy_cfg.get("model_name_or_path")
    wm_model_path = wm_cfg.get("model_name_or_path")

    use_world_model = features.get("use_world_model", False)
    use_multi_round = features.get("use_multi_round", False)

    env = build_environment(config.get("environment", {"type": "mock_retail"}))
    validate_coevolution_config_or_raise(config, env=env)
    tool_schemas = env.tool_schemas
    config.setdefault("tools", tool_schemas)

    train_tasks, val_tasks, test_tasks = load_tasks(config)
    _check_task_id_overlap(train_tasks, val_tasks, test_tasks)

    num_rounds = config.get("experiment", {}).get("num_rounds", 1)
    if not use_multi_round:
        num_rounds = 1

    experiment_id = config.get("experiment", {}).get("name", "coevolution")
    output_dir = layout.outputs_root / experiment_id
    output_dir.mkdir(parents=True, exist_ok=True)

    if dry_run:
        print("[DRY RUN] Configuration check:")
        print(f"  experiment_id: {experiment_id}")
        print(f"  policy_model_path: {policy_model_path}")
        print(f"  train_tasks: {len(train_tasks)}, val_tasks: {len(val_tasks)}, test_tasks: {len(test_tasks)}")
        print(f"  num_rounds: {num_rounds}")
        print(f"  features: {features}")
        print(f"  output_dir: {output_dir}")
        print("[DRY RUN] Check complete. No models loaded, no training performed.")
        return {"dry_run": True, "experiment_id": experiment_id}

    import shutil
    shutil.copy2(config_path, output_dir / "config_snapshot.yaml")

    runner = CoEvolutionRunner(config, output_dir)

    base_model, base_tokenizer = _load_policy_model(policy_model_path)
    base_eval_dir = output_dir / "base_eval"
    base_metrics = _evaluate(base_model, base_tokenizer, env, val_tasks, config, policy_label="base", output_dir=base_eval_dir)
    print(f"  Base: {base_metrics.get('success_count', 0)}/{base_metrics.get('num_episodes', 0)} success ({base_metrics.get('task_success_rate', base_metrics.get('success_rate', 0)):.1%})")
    write_json(base_metrics, output_dir / "base_metrics.json")

    summary = runner.run_all_rounds(
        env=env,
        train_tasks=train_tasks,
        val_tasks=val_tasks,
        test_tasks=test_tasks,
        policy_model_path=policy_model_path,
        wm_model_path=wm_model_path,
        base_metrics=base_metrics,
        resume_from_round=resume_from_round,
        base_model=base_model,
        base_tokenizer=base_tokenizer,
    )

    summary["experiment_id"] = experiment_id

    all_round_metrics = runner.all_round_metrics
    comparison = generate_comparison_table(
        [{"round_id": "base", "policy_metrics": base_metrics}]
        + all_round_metrics
    )
    print("\n" + "=" * 60)
    print("CO-EVOLUTION RESULTS")
    print("=" * 60)
    print(comparison)
    print("=" * 60)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run customer service co-evolution loop.")
    parser.add_argument("--config", required=True, help="Experiment config YAML path.")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume-from-round", type=int, default=None, help="Resume from a specific round (requires existing checkpoint).")
    parser.add_argument("--policy-model-path", default=None, help="Override policy model path (overrides config).")
    parser.add_argument("--world-model-path", default=None, help="Override world model path (overrides config).")
    args = parser.parse_args()

    result = run_co_evolution(
        args.config,
        project_root=args.project_root,
        dry_run=args.dry_run,
        resume_from_round=args.resume_from_round,
        policy_model_path_override=args.policy_model_path,
        world_model_path_override=args.world_model_path,
    )
    if result:
        rounds_completed = result.get("num_rounds_completed", 0)
        print(f"\nRounds completed: {rounds_completed}")
        print(f"Output directory: coevolution_run/")


if __name__ == "__main__":
    main()
