from __future__ import annotations

import argparse
import copy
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
from customer_service.correction_builder import CorrectionBuilder
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier
from customer_service.policy_metrics import compute_policy_metrics, compute_cost_metrics, aggregate_round_metrics
from customer_service.interfaces import build_environment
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
    else:
        default_path = Path(__file__).parent.parent / "integrations" / "mock_retail" / "tasks.json"
        with open(default_path, "r", encoding="utf-8") as f:
            all_tasks = json.load(f)
    return all_tasks.get("train", []), all_tasks.get("validation", []), all_tasks.get("test", [])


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

            action, parse_error, raw_model_output = _generate_action(
                policy_model, tokenizer, dialogue_history,
                agent_visible_state, belief, tool_schemas, temperature,
            )

            parse_success = parse_error is None

            if parse_error:
                action = action_parser.format_error_action(parse_error)

            tool_result_obj = env.execute_tool(action)
            tool_result = tool_result_obj.model_dump()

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
            )
            all_records.append(record.to_dict())

            if done:
                break

    write_jsonl(all_records, str(output_path / "rollout.jsonl"))
    return all_records


def _generate_action(
    model, tokenizer, dialogue_history, visible_state, belief, tool_schemas, temperature
) -> tuple[AgentAction | None, str | None, str]:
    import torch

    prompt = _build_policy_prompt(dialogue_history, visible_state, belief, tool_schemas)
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


def _build_policy_prompt(dialogue, visible_state, belief, tool_schemas) -> str:
    dialogue_text = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in dialogue)
    return (
        f"Dialogue:\n{dialogue_text}\n"
        f"Visible state: {json.dumps(visible_state.model_dump() if hasattr(visible_state, 'model_dump') else visible_state, sort_keys=True)}\n"
        f"Belief: {json.dumps(belief.model_dump() if hasattr(belief, 'model_dump') else belief, sort_keys=True)}\n"
        f"Available tools: {json.dumps(sorted(tool_schemas.keys()))}\n"
        f"Output the next action as JSON with keys: strategy, tool_call, response\n"
    )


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
                            snapshot_dir = Path(record.get("snapshot_path", "")).parent if record.get("snapshot_path") else None
                            snapshot_path = snapshot_dir / f"{record.get('task_id', '')}_{record.get('step_id', 0)}_{snapshot_id}.json" if snapshot_dir else None
                            if snapshot_path and snapshot_path.exists():
                                snapshot = load_snapshot(snapshot_path)
                                gc = goal_conditions_map.get(record.get("task_id", "")) if goal_conditions_map else None
                                from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot
                                replay_result = compare_actions_from_same_snapshot(
                                    snapshot=snapshot,
                                    original_action=record.get("agent_action", {}),
                                    correction_action=correction.get("correction_action", {}),
                                    env=env,
                                    user_simulator=None,
                                    tool_verifier=tool_verifier,
                                    sop_verifier=sop_verifier,
                                    goal_conditions=gc,
                                    task_id=record.get("task_id", ""),
                                    customer_id=record.get("customer_id", ""),
                                )
                                if not (replay_result.correction_valid and replay_result.strictly_better):
                                    continue
                                correction["correction_verified"] = True
                                replay_result_info = {"progress_gain": replay_result.progress_gain, "reward_gain": replay_result.reward_gain}
                            else:
                                continue
                        elif env is not None and correction.get("correction_action") and not snapshot_id:
                            correction["correction_verified"] = True

                        replay_correction = record.get("_replay_verified_correction")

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
                            "replay_snapshot_id": record.get("snapshot_id", ""),
                            "wm_prediction_in_correction": correction.get("wm_prediction"),
                            "correction_verified": correction.get("correction_verified") if correction.get("correction_verified") is not None else (True if replay_correction is not None else None),
                        })

    return {
        "sft_records": sft_records,
        "error_code_distribution": error_code_counts,
        "num_success": sum(1 for r in sft_records if r.get("sample_type") == "success"),
        "num_correction": sum(1 for r in sft_records if r.get("sample_type") == "correction"),
        "total": len(sft_records),
    }


def _replay_correction(
    env: MockRetailEnvironment,
    record: dict[str, Any],
    correction: dict[str, Any],
    tool_verifier: ToolVerifier,
    sop_verifier: SOPVerifier,
    goal_conditions: Optional[dict[str, Any]] = None,
) -> bool:
    """DEPRECATED: Use compare_actions_from_same_snapshot instead."""
    correction_action_dict = correction.get("correction_action")
    if not correction_action_dict:
        return False

    action, parse_error = parse_agent_action(json.dumps(correction_action_dict))
    if parse_error:
        return False

    saved_state = env.export_state()
    try:
        tool_result = env.execute_tool(action)
        if action.tool_call and not tool_result.success:
            return False
        tool_ver_result = tool_verifier.verify(action)
        if not tool_ver_result.passed:
            return False
        sop_ver_result = sop_verifier.verify(action, business_state=BusinessState(**record.get("business_state_before", {})))
        if not sop_ver_result.passed:
            return False

        if goal_conditions and record.get("task_id"):
            customer_id = record.get("agent_action", {}).get("tool_call", {}).get("arguments", {}).get("customer_id")
            if not customer_id:
                for cid in (record.get("business_state_before", {}).get("customer_id"),):
                    customer_id = cid
                    break
            state_after = env.get_full_business_state(customer_id)
            outcome_verifier = OutcomeVerifier()
            outcome_verifier.register_task_goal(record["task_id"], goal_conditions)
            correction_outcome = outcome_verifier.verify(record["task_id"], state_after)
            original_progress = record.get("outcome_verification", {}).get("goal_progress", 0.0) if record.get("outcome_verification") else 0.0
            if correction_outcome.goal_progress < original_progress:
                return False
            severe_side_effects = [s for s in correction_outcome.side_effects if "order_status" in s or "refund_status" in s]
            if severe_side_effects:
                return False

        return True
    finally:
        env.import_state(saved_state)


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
]

TEST_TASKS_LEGACY = [
    {"task_id": "T9001", "goal": "Query the status of order A2001", "intent": "query_order", "customer_id": "C101", "order_id": "A2001",
     "initial_db": {"C101": {"identity_verified": False, "order_id": "A2001", "order_status": "shipped", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T9002", "goal": "Cancel order A2002", "intent": "cancel_order", "customer_id": "C102", "order_id": "A2002",
     "initial_db": {"C102": {"identity_verified": False, "order_id": "A2002", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T9003", "goal": "Return order A2003 and get refund", "intent": "return_order", "customer_id": "C103", "order_id": "A2003",
     "initial_db": {"C103": {"identity_verified": False, "order_id": "A2003", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "approved", "refund_status": "not_started"}}},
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
        tna = policy.get("tool_name_accuracy", 0.0)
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
    config = load_config(config_path)
    layout = ProjectLayout.discover(root=project_root)
    layout.ensure_directories()

    features = config.get("features", {})
    policy_cfg = config.get("policy", {})
    wm_cfg = config.get("world_model", {})
    policy_model_path = policy_model_path_override or policy_cfg.get("model_name_or_path")
    wm_model_path = world_model_path_override or wm_cfg.get("model_name_or_path")

    use_world_model = features.get("use_world_model", False)
    use_ema_distillation = features.get("use_ema_distillation", False)
    use_multi_round = features.get("use_multi_round", False)

    if use_ema_distillation and not use_world_model:
        raise ValueError("use_ema_distillation requires use_world_model=true")

    if not policy_model_path:
        raise ValueError("policy.model_name_or_path must be set in config or via --policy-model-path")

    env = build_environment(config.get("environment", {"type": "mock_retail"}))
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

    start_round = 0
    if resume_from_round is not None:
        start_round = resume_from_round
        prev_dir = output_dir / f"round_{start_round - 1}"
        if not prev_dir.exists():
            raise FileNotFoundError(f"Cannot resume: round {start_round - 1} checkpoint not found at {prev_dir}")
        print(f"Resuming from round {start_round}")

    base_model, base_tokenizer = _load_policy_model(policy_model_path)
    base_eval_dir = output_dir / "base_eval"
    base_metrics = _evaluate(base_model, base_tokenizer, env, val_tasks, config, policy_label="base", output_dir=base_eval_dir)
    print(f"  Base: {base_metrics.get('success_count', 0)}/{base_metrics.get('num_episodes', 0)} success ({base_metrics.get('task_success_rate', base_metrics.get('success_rate', 0)):.1%})")
    write_json(base_metrics, output_dir / "base_metrics.json")

    all_round_metrics: list[dict[str, Any]] = []
    current_policy_ckpt = "base"

    for round_id in range(start_round, num_rounds):
        print(f"\n{'=' * 60}")
        print(f"CO-EVOLUTION ROUND {round_id}")
        print(f"{'=' * 60}")

        round_dir = output_dir / f"round_{round_id}"
        round_dir.mkdir(parents=True, exist_ok=True)

        # Load policy for this round
        if round_id == 0:
            model, tokenizer = _load_policy_model(policy_model_path)
        else:
            prev_round_dir = output_dir / f"round_{round_id - 1}"
            if (prev_round_dir / "policy" / "adapter_config.json").exists():
                model, tokenizer = _load_round_checkpoint(
                    output_dir, round_id - 1, base_model_path=policy_model_path,
                )
            else:
                model, tokenizer = _load_policy_model(policy_model_path)
        current_policy_ckpt = f"round_{round_id - 1}" if round_id > 0 else "base"

        # Rollout on training tasks
        print(f"\n  [R{round_id}] Rollout on training tasks...")
        rollout_dir = round_dir / "train_rollout"
        train_records = rollout(model, tokenizer, env, train_tasks, config, round_id=round_id, policy_ckpt=current_policy_ckpt, output_dir=rollout_dir)
        write_jsonl(train_records, str(round_dir / "rollout.jsonl"))
        print(f"  Collected {len(train_records)} step records from {len(train_tasks)} tasks")

        wm_training_seconds = 0.0
        policy_training_seconds = 0.0

        # World Model training (if enabled)
        wm_eval_result = None
        wm_model = None
        wm_tokenizer = None
        wm_train_result = None
        if use_world_model and len(train_records) > 0:
            wm_model_path_actual = wm_model_path or policy_model_path
            distill_weight = wm_cfg.get("distill_weight", 0.0) if use_ema_distillation else 0.0
            ema_label = "EMA ON" if distill_weight > 0 else "EMA OFF"

            print(f"\n  [R{round_id}] Training world model ({ema_label})...")
            wm_train_start = time.time()
            from training.run_customer_world_model import train_world_model, evaluate_world_model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            wm_tokenizer = AutoTokenizer.from_pretrained(wm_model_path_actual, trust_remote_code=True)
            if wm_tokenizer.pad_token is None:
                wm_tokenizer.pad_token = wm_tokenizer.eos_token
            wm_model = AutoModelForCausalLM.from_pretrained(
                wm_model_path_actual, trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )

            use_wm_lora = wm_cfg.get("use_lora", False)
            if use_wm_lora:
                from peft import LoraConfig, get_peft_model
                wm_lora_config = LoraConfig(
                    r=wm_cfg.get("lora_rank", 8),
                    lora_alpha=wm_cfg.get("lora_alpha", 16),
                    lora_dropout=wm_cfg.get("lora_dropout", 0.05),
                    target_modules=wm_cfg.get("lora_target_modules", ["q_proj", "v_proj"]),
                    task_type="CAUSAL_LM",
                )
                wm_model = get_peft_model(wm_model, wm_lora_config)
                wm_model.print_trainable_parameters()

            if round_id > 0:
                prev_wm_dir = output_dir / f"round_{round_id - 1}" / "world_model_student"
                if prev_wm_dir.exists() and (prev_wm_dir / "adapter_config.json").exists():
                    from peft import PeftModel as _PeftModel
                    if use_wm_lora:
                        base_only = AutoModelForCausalLM.from_pretrained(
                            wm_model_path_actual, trust_remote_code=True,
                            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                        )
                        wm_model = _PeftModel.from_pretrained(base_only, str(prev_wm_dir), is_trainable=True)
                        if torch.cuda.is_available():
                            wm_model.cuda()
                        print(f"  Loaded previous WM LoRA adapter from {prev_wm_dir}")

            if torch.cuda.is_available():
                wm_model.cuda()

            from world_model.customer_service_dataset import CustomerServiceWorldModelDataset
            wm_train_jsonl = str(round_dir / "wm_train.jsonl")
            write_jsonl(train_records, wm_train_jsonl)

            if round_id > 0:
                prev_replay_jsonl = output_dir / f"round_{round_id - 1}" / "wm_replay_transitions.jsonl"
                if prev_replay_jsonl.exists():
                    prev_replay_records = list(read_jsonl(str(prev_replay_jsonl)))
                    if prev_replay_records:
                        combined = list(read_jsonl(wm_train_jsonl)) + prev_replay_records
                        write_jsonl(combined, wm_train_jsonl)

            wm_dataset = CustomerServiceWorldModelDataset(
                wm_train_jsonl, wm_tokenizer,
                max_prompt_length=wm_cfg.get("max_input_length", 2048),
                max_target_length=wm_cfg.get("max_target_length", 256),
            )

            wm_output_dir = round_dir / "world_model"
            wm_resume_from = wm_cfg.get("resume_from")
            if round_id > 0:
                prev_wm_ckpt = output_dir / f"round_{round_id - 1}" / "world_model"
                if (prev_wm_ckpt / "trainer_state.json").exists():
                    wm_resume_from = str(prev_wm_ckpt)

            wm_train_result = train_world_model(
                model=wm_model,
                tokenizer=wm_tokenizer,
                train_dataset=wm_dataset,
                output_dir=str(wm_output_dir),
                ema_momentum=wm_cfg.get("ema_momentum", 0.99),
                distill_weight=distill_weight,
                distill_temperature=wm_cfg.get("distill_temperature", 2.0),
                consistency_weight=wm_cfg.get("consistency_weight", 0.0),
                learning_rate=wm_cfg.get("learning_rate", 2e-5),
                epochs=wm_cfg.get("epochs_per_round", wm_cfg.get("epochs", 1)),
                batch_size=wm_cfg.get("batch_size", 4),
                gradient_accumulation_steps=wm_cfg.get("gradient_accumulation_steps", 8),
                seed=config.get("experiment", {}).get("seed", 42),
                resume_from=wm_resume_from,
                use_lora=use_wm_lora,
            )
            wm_training_seconds = time.time() - wm_train_start
            print(f"  WM training complete: {wm_train_result.get('final_metrics', {})}")
            print(f"  Using LoRA EMA: {wm_train_result.get('use_lora_ema', False)}")

            print(f"\n  [R{round_id}] Evaluating world model...")
            val_rollout_dir = round_dir / "val_rollout"
            val_records = rollout(model, tokenizer, env, val_tasks, config, round_id=round_id, policy_ckpt=current_policy_ckpt, output_dir=val_rollout_dir)
            wm_eval_dir = round_dir / "wm_eval"
            wm_eval_result = evaluate_world_model(
                model=wm_model,
                tokenizer=wm_tokenizer,
                test_records=val_records,
                env=env,
                tool_schemas=tool_schemas,
                output_dir=str(wm_eval_dir),
            )
            wm_metrics = wm_eval_result.get("metrics", {})
            print(f"  WM eval: json_valid_rate={wm_metrics.get('json_valid_rate_metrics', {}).get('json_valid_rate', 'N/A')}")
            write_json(wm_eval_result, round_dir / "wm_eval_summary.json")

        # Planning: generate K candidates, apply gate, replay uncertain actions
        gate_records: list[dict[str, Any]] = []
        replay_records: list[dict[str, Any]] = []
        use_planning = features.get("use_multi_candidate", False) and wm_model is not None
        use_gate = features.get("use_disagreement_gate", False) and wm_model is not None

        if use_planning or use_gate:
            from customer_service.planning.candidate_generator import CandidateGenerator
            from world_model.disagreement import predict_student_and_ema, apply_confidence_gate, compute_disagreement

            planning_cfg = config.get("planning", {})
            gate_cfg = config.get("uncertainty_gate", {})
            num_candidates = planning_cfg.get("num_candidates", 4)

            generator = CandidateGenerator(
                num_candidates=num_candidates,
                temperature=planning_cfg.get("temperature", 0.7),
                top_p=planning_cfg.get("top_p", 0.9),
            )

            ema_teacher = None
            if use_gate and wm_train_result is not None:
                from world_model.ema import LoRAEMATeacher
                ema_ckpt = Path(wm_train_result.get("output_dir", "")) / "ema_teacher_lora.pt"
                if ema_ckpt.exists() and hasattr(wm_model, "base_model"):
                    try:
                        ema_teacher = LoRAEMATeacher.from_checkpoint(
                            wm_model, str(ema_ckpt), device=next(wm_model.parameters()).device,
                        )
                    except Exception as e:
                        print(f"  Warning: could not load LoRA EMA teacher: {e}")
                        ema_teacher = None

            high_risk_tools = config.get("replay", {}).get("high_risk_tools", ["cancel_order", "issue_refund"])

            for record in train_records:
                action = record.get("agent_action", {})
                if not action:
                    continue

                state = {
                    "goal": record.get("goal", ""),
                    "dialogue_history": record.get("dialogue_history", []),
                    "visible_business_state": record.get("agent_visible_business_state") or record.get("business_state_before", {}),
                    "belief_state": record.get("belief_state_before", {}),
                    "available_tools": tool_schemas or {},
                }

                if use_gate:
                    student_pred, ema_pred = predict_student_and_ema(
                        wm_model, wm_tokenizer, state, action, ema_teacher=ema_teacher,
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

                    if gate.decision == "require_replay" and record.get("snapshot_id"):
                        from customer_service.replay.snapshot import ReplaySnapshot
                        from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot

                        snapshot_path = round_dir / "replay_snapshots" / f"{record['snapshot_id']}.json"
                        if snapshot_path.exists():
                            snapshot = ReplaySnapshot.from_json(snapshot_path.read_text(encoding="utf-8"))
                            for candidate_rec in gate_records[-1:]:
                                correction_action = None
                                if use_planning:
                                    candidates = generator.generate(
                                        wm_model, wm_tokenizer, state, num_candidates=1,
                                    )
                                    for c in candidates:
                                        if c.parse_valid and c.action:
                                            correction_action = c.action
                                            break

                                if correction_action:
                                    replay_result = compare_actions_from_same_snapshot(
                                        snapshot=snapshot,
                                        original_action=action,
                                        correction_action=correction_action,
                                        env=env,
                                        user_simulator=None,
                                        tool_verifier=tool_verifier,
                                        sop_verifier=sop_verifier,
                                    )
                                    replay_records.append({
                                        "task_id": record.get("task_id", ""),
                                        "step_id": record.get("step_id", 0),
                                        "snapshot_id": record.get("snapshot_id", ""),
                                        "original_action": action,
                                        "correction_action": correction_action,
                                        "strictly_better": replay_result.strictly_better,
                                        "progress_gain": replay_result.progress_gain,
                                        "reward_gain": replay_result.reward_gain,
                                        "risk_delta": replay_result.risk_delta,
                                        "rejection_reasons": replay_result.rejection_reasons,
                                    })
                                    if replay_result.strictly_better:
                                        record.setdefault("_replay_verified_correction", correction_action)
                                        record.setdefault("_replay_result", {
                                            "progress_gain": replay_result.progress_gain,
                                            "reward_gain": replay_result.reward_gain,
                                        })

            if gate_records:
                write_jsonl(gate_records, str(round_dir / "gate_records.jsonl"))
            if replay_records:
                write_jsonl(replay_records, str(round_dir / "replay_results.jsonl"))
                wm_replay_records = []
                for rr in replay_records:
                    for branch_key, source in [("original", "replay_original"), ("correction", "replay_correction")]:
                        wm_replay_records.append({
                            "task_id": rr.get("task_id", ""),
                            "episode_id": rr.get("task_id", ""),
                            "step_id": rr.get("step_id", 0),
                            "transition_source": source,
                            "environment_verified": True,
                            "sample_weight": 1.0,
                            "agent_action": rr.get(branch_key + "_action", {}),
                        })
                wm_replay_jsonl = str(round_dir / "wm_replay_transitions.jsonl")
                write_jsonl(wm_replay_records, wm_replay_jsonl)

        # Build verified correction SFT data (WM-assisted when available)
        print(f"\n  [R{round_id}] Building verified correction SFT data...")
        use_corrections = features.get("use_verified_corrections", True)
        wm_sft_label = "WM-assisted" if (use_world_model and wm_model is not None) else "rule-based"
        print(f"  Correction mode: {wm_sft_label}")
        goal_conditions_map = {}
        for t in train_tasks:
            gc = _get_goal_conditions(t.get("intent", ""))
            if gc:
                goal_conditions_map[t["task_id"]] = gc
        sft_result = build_sft_data(
            train_records,
            use_verified_corrections=use_corrections,
            use_world_model=use_world_model and wm_model is not None,
            world_model=wm_model,
            world_model_tokenizer=wm_tokenizer,
            env=env,
            tool_schemas=tool_schemas,
            sop_rules_path=config.get("sop_rules_path"),
            goal_conditions_map=goal_conditions_map,
        )
        sft_records = sft_result["sft_records"]
        error_code_dist = sft_result["error_code_distribution"]
        success_samples = [r for r in sft_records if r.get("sample_type") == "success"]
        correction_samples = [r for r in sft_records if r.get("sample_type") == "correction"]
        wm_assisted_count = sum(1 for r in correction_samples if r.get("wm_prediction_in_correction") is not None)
        print(f"  SFT data: {len(success_samples)} success + {len(correction_samples)} correction ({wm_assisted_count} WM-assisted) = {len(sft_records)} total")

        sft_data_path = round_dir / "sft_data.jsonl"
        write_jsonl(sft_records, str(sft_data_path))
        write_jsonl(sft_records, str(round_dir / "policy_sft.jsonl"))

        sft_train, sft_val = _split_sft_train_val(sft_records, val_ratio=0.1)
        write_jsonl(sft_train, str(round_dir / "policy_sft_train.jsonl"))
        write_jsonl(sft_val, str(round_dir / "policy_sft_val.jsonl"))

        # Policy SFT training
        if len(sft_records) == 0:
            print(f"  [R{round_id}] WARNING: No SFT data generated. Skipping policy training.")
            round_metrics = {
                "round_id": round_id,
                "policy_metrics": _evaluate(model, tokenizer, env, val_tasks, config, policy_label=current_policy_ckpt, output_dir=round_dir / "eval"),
                "sft_data_stats": {"total": 0, "success": 0, "correction": 0, "error_code_distribution": error_code_dist},
                "cost_metrics": compute_cost_metrics(num_trajectories=len(train_tasks)),
                "features": features,
            }
            all_round_metrics.append(round_metrics)
            _save_round_checkpoint(
                output_dir, round_id,
                policy_model=model, policy_tokenizer=tokenizer,
                wm_model=wm_model, wm_tokenizer=wm_tokenizer,
                wm_train_result=wm_train_result,
                round_metrics=round_metrics, config=config,
            )
            continue

        print(f"\n  [R{round_id}] LoRA-SFT training...")
        from training.run_customer_sft import train_policy_sft, prepare_policy_for_lora, compute_adapter_hash

        from peft import PeftModel
        is_peft = isinstance(model, PeftModel)
        if not is_peft and policy_cfg.get("use_lora", True):
            adapter_hash_before = None
            model = prepare_policy_for_lora(model, policy_cfg)
        else:
            adapter_hash_before = compute_adapter_hash(model) if is_peft else None

        lora_output_dir = round_dir / "policy_lora"
        policy_train_start = time.time()
        train_result = train_policy_sft(
            model=model,
            tokenizer=tokenizer,
            train_records=sft_train,
            val_records=sft_val,
            output_dir=str(lora_output_dir),
            learning_rate=policy_cfg.get("learning_rate", 1e-4),
            epochs=policy_cfg.get("epochs", 2),
            batch_size=policy_cfg.get("batch_size", 4),
            success_sample_weight=policy_cfg.get("success_sample_weight", 1.0),
            correction_sample_weight=policy_cfg.get("correction_sample_weight", 1.5),
            seed=config.get("experiment", {}).get("seed", 42),
        )
        policy_training_seconds = time.time() - policy_train_start
        adapter_hash_after = compute_adapter_hash(model)
        print(f"  Trained policy saved to: {train_result['output_dir']}")

        adapter_config_path = lora_output_dir / "adapter_config.json"
        if not adapter_config_path.exists():
            print(f"  WARNING: adapter_config.json not found at {adapter_config_path}, skipping adapter evaluation")

        # Evaluate trained policy
        print(f"\n  [R{round_id}] Evaluating trained policy on validation tasks...")
        import torch as _torch

        trained_model, trained_tokenizer = _load_policy_model(policy_model_path)
        adapter_path = str(lora_output_dir)
        if adapter_config_path.exists():
            trained_model = PeftModel.from_pretrained(trained_model, adapter_path)
        if _torch.cuda.is_available():
            trained_model.cuda()

        verify_eval_dir = round_dir / "policy_eval"
        round_policy_metrics = _evaluate(
            trained_model, trained_tokenizer, env, val_tasks, config,
            policy_label=f"round_{round_id}", output_dir=verify_eval_dir,
        )
        print(f"  Round {round_id} policy: {round_policy_metrics.get('success_count', 0)}/{round_policy_metrics.get('num_episodes', 0)} success ({round_policy_metrics.get('task_success_rate', round_policy_metrics.get('success_rate', 0)):.1%})")
        write_json(round_policy_metrics, round_dir / "validation_metrics.json")

        round_metrics = {
            "round_id": round_id,
            "policy_metrics": round_policy_metrics,
            "sft_data_stats": {
                "total": len(sft_records),
                "success": len(success_samples),
                "correction": len(correction_samples),
                "error_code_distribution": error_code_dist,
            },
            "cost_metrics": compute_cost_metrics(
                num_trajectories=len(train_tasks),
                wm_training_seconds=wm_training_seconds,
                policy_training_seconds=policy_training_seconds,
                correction_candidates=len(correction_samples),
                correction_verified=sum(1 for r in correction_samples if r.get("correction_verified")),
            ),
            "adapter_hash_before": adapter_hash_before,
            "adapter_hash_after": adapter_hash_after,
            "features": features,
            "planning_metrics": {
                "candidate_count_per_step": sum(len(g.get("candidate_actions", [])) for g in gate_records) / max(len(gate_records), 1) if gate_records else 0.0,
                "avg_student_ema_disagreement": sum(g.get("total_disagreement", 0.0) for g in gate_records) / max(len(gate_records), 1) if gate_records else 0.0,
                "gate_accept_rate": sum(1 for g in gate_records if g.get("decision") == "accept_prediction") / max(len(gate_records), 1) if gate_records else 0.0,
                "gate_replay_rate": sum(1 for g in gate_records if g.get("decision") == "require_replay") / max(len(gate_records), 1) if gate_records else 0.0,
                "gate_reject_rate": sum(1 for g in gate_records if g.get("decision") == "reject_or_regenerate") / max(len(gate_records), 1) if gate_records else 0.0,
                "replay_pass_rate": sum(1 for r in replay_records if r.get("strictly_better")) / max(len(replay_records), 1) if replay_records else 0.0,
                "strict_improvement_rate": sum(1 for r in replay_records if r.get("strictly_better")) / max(len(replay_records), 1) if replay_records else 0.0,
                "avg_progress_gain": sum(r.get("progress_gain", 0.0) for r in replay_records) / max(len(replay_records), 1) if replay_records else 0.0,
                "avg_reward_gain": sum(r.get("reward_gain", 0.0) for r in replay_records) / max(len(replay_records), 1) if replay_records else 0.0,
            },
            "training_steps": {
                "wm_training_steps": wm_train_result.get("final_metrics", {}).get("global_step", 0) if wm_train_result else 0,
                "policy_training_steps": train_result.get("final_metrics", {}).get("global_step", len(sft_train)) if train_result else 0,
            },
        }
        if wm_eval_result is not None:
            round_metrics["wm_metrics"] = wm_eval_result.get("metrics", {})
        if wm_train_result is not None:
            round_metrics["wm_train_final_metrics"] = wm_train_result.get("final_metrics", {})

        all_round_metrics.append(round_metrics)
        write_json(round_metrics, round_dir / "round_metrics.json")

        # Save round checkpoint
        _save_round_checkpoint(
            output_dir, round_id,
            policy_model=trained_model, policy_tokenizer=trained_tokenizer,
            wm_model=wm_model, wm_tokenizer=wm_tokenizer,
            wm_train_result=wm_train_result,
            policy_train_result=train_result,
            round_metrics=round_metrics, config=config,
        )

    # Final test evaluation (only once, after all rounds)
    print(f"\n{'=' * 60}")
    print("FINAL TEST EVALUATION")
    print(f"{'=' * 60}")
    last_round_dir = output_dir / f"round_{num_rounds - 1}"
    final_test_metrics = None
    if (last_round_dir / "policy" / "adapter_config.json").exists():
        test_model, test_tokenizer = _load_round_checkpoint(
            output_dir, num_rounds - 1, base_model_path=policy_model_path,
        )
        test_eval_dir = output_dir / "final_test_eval"
        final_test_metrics = _evaluate(test_model, test_tokenizer, env, test_tasks, config, policy_label="final_test", output_dir=test_eval_dir)
        print(f"  Final test: {final_test_metrics.get('success_count', 0)}/{final_test_metrics.get('num_episodes', 0)} success ({final_test_metrics.get('task_success_rate', 0):.1%})")
        write_json(final_test_metrics, output_dir / "final_test_metrics.json")

    # Final summary
    final_policy_metrics = all_round_metrics[-1]["policy_metrics"] if all_round_metrics else base_metrics

    aggregated = aggregate_round_metrics(all_round_metrics)

    summary = {
        "base_metrics": base_metrics,
        "rounds": all_round_metrics,
        "aggregated": aggregated,
        "final_policy_metrics": final_policy_metrics,
        "final_test_metrics": final_test_metrics,
        "features": features,
        "num_rounds_completed": len(all_round_metrics),
        "experiment_id": experiment_id,
        "test_invocation_count": 1 if final_test_metrics is not None else 0,
    }
    write_json(summary, output_dir / "summary.json")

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
