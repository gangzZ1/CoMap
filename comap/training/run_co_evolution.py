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
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).expanduser().resolve().open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _get_goal_conditions(intent: str) -> dict[str, Any]:
    if intent == "cancel_order":
        return {"order_status": "cancelled"}
    elif intent == "return_order":
        return {"refund_status": "issued"}
    elif intent == "query_order":
        return {"identity_verified": True}
    return {}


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

    for record in records:
        if record.get("success") or (record.get("done") and record.get("reward", 0) > 0):
            sft_records.append({**record, "sample_type": "success"})
        elif (not success_only) and use_verified_corrections and (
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
                if env is not None and correction.get("correction_action"):
                    verified = _replay_correction(env, record, correction, tool_verifier, sop_verifier)
                    correction["correction_verified"] = verified
                    if not verified:
                        continue
                sft_records.append({
                    **record,
                    "correction_action": correction.get("correction_action"),
                    "sample_type": "correction",
                    "original_error_codes": correction.get("original_error_codes", []),
                    "wm_prediction_in_correction": correction.get("wm_prediction"),
                    "correction_verified": correction.get("correction_verified"),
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
        if (ema_src / "ema_teacher.pt").exists():
            import shutil
            shutil.copy2(ema_src / "ema_teacher.pt", round_dir / "world_model_ema_teacher.pt")
        if (ema_src / "ema_teacher_lora.pt").exists():
            import shutil
            shutil.copy2(ema_src / "ema_teacher_lora.pt", round_dir / "world_model_ema_teacher_lora.pt")
        if (ema_src / "ema_teacher_adapter").is_dir():
            import shutil
            dst = round_dir / "world_model_ema_teacher_adapter"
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
        model = PeftModel.from_pretrained(model, str(policy_adapter_dir))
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


def run_co_evolution(config_path: str, *, project_root: Optional[str] = None, dry_run: bool = False, resume_from_round: Optional[int] = None) -> dict[str, Any]:
    config = load_config(config_path)
    layout = ProjectLayout.discover(root=project_root)
    layout.ensure_directories()

    features = config.get("features", {})
    policy_cfg = config.get("policy", {})
    wm_cfg = config.get("world_model", {})
    policy_model_path = policy_cfg.get("model_name_or_path")

    use_world_model = features.get("use_world_model", False)
    use_ema_distillation = features.get("use_ema_distillation", False)
    use_multi_round = features.get("use_multi_round", False)

    if use_ema_distillation and not use_world_model:
        raise ValueError("use_ema_distillation requires use_world_model=true")

    if not policy_model_path:
        raise ValueError("policy.model_name_or_path must be set in config or via --policy-model-path")

    env = MockRetailEnvironment()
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
        print(f"  Collected {len(train_records)} step records from {len(train_tasks)} tasks")

        wm_training_seconds = 0.0
        policy_training_seconds = 0.0

        # World Model training (if enabled)
        wm_eval_result = None
        wm_model = None
        wm_tokenizer = None
        wm_train_result = None
        if use_world_model and len(train_records) > 0:
            wm_model_path = wm_cfg.get("model_name_or_path") or policy_model_path
            distill_weight = wm_cfg.get("distill_weight", 0.0) if use_ema_distillation else 0.0
            ema_label = "EMA ON" if distill_weight > 0 else "EMA OFF"

            print(f"\n  [R{round_id}] Training world model ({ema_label})...")
            wm_train_start = time.time()
            from training.run_customer_world_model import train_world_model, evaluate_world_model
            from transformers import AutoModelForCausalLM, AutoTokenizer

            wm_tokenizer = AutoTokenizer.from_pretrained(wm_model_path, trust_remote_code=True)
            if wm_tokenizer.pad_token is None:
                wm_tokenizer.pad_token = wm_tokenizer.eos_token
            wm_model = AutoModelForCausalLM.from_pretrained(
                wm_model_path, trust_remote_code=True,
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
                            wm_model_path, trust_remote_code=True,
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

        # Build verified correction SFT data (WM-assisted when available)
        print(f"\n  [R{round_id}] Building verified correction SFT data...")
        use_corrections = features.get("use_verified_corrections", True)
        wm_sft_label = "WM-assisted" if (use_world_model and wm_model is not None) else "rule-based"
        print(f"  Correction mode: {wm_sft_label}")
        sft_result = build_sft_data(
            train_records,
            use_verified_corrections=use_corrections,
            use_world_model=use_world_model and wm_model is not None,
            world_model=wm_model,
            world_model_tokenizer=wm_tokenizer,
            env=env,
            tool_schemas=tool_schemas,
            sop_rules_path=config.get("sop_rules_path"),
        )
        sft_records = sft_result["sft_records"]
        error_code_dist = sft_result["error_code_distribution"]
        success_samples = [r for r in sft_records if r.get("sample_type") == "success"]
        correction_samples = [r for r in sft_records if r.get("sample_type") == "correction"]
        wm_assisted_count = sum(1 for r in correction_samples if r.get("wm_prediction_in_correction") is not None)
        print(f"  SFT data: {len(success_samples)} success + {len(correction_samples)} correction ({wm_assisted_count} WM-assisted) = {len(sft_records)} total")

        sft_data_path = round_dir / "sft_data.jsonl"
        write_jsonl(sft_records, str(sft_data_path))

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
        from training.run_customer_sft import train_policy_sft

        lora_output_dir = round_dir / "policy_lora"
        policy_train_start = time.time()
        train_result = train_policy_sft(
            model=model,
            tokenizer=tokenizer,
            train_records=sft_records,
            val_records=sft_records[:max(1, len(sft_records) // 10)],
            output_dir=str(lora_output_dir),
            learning_rate=policy_cfg.get("learning_rate", 1e-4),
            epochs=policy_cfg.get("epochs", 2),
            batch_size=policy_cfg.get("batch_size", 4),
            success_sample_weight=policy_cfg.get("success_sample_weight", 1.0),
            correction_sample_weight=policy_cfg.get("correction_sample_weight", 1.5),
            seed=config.get("experiment", {}).get("seed", 42),
        )
        policy_training_seconds = time.time() - policy_train_start
        print(f"  Trained policy saved to: {train_result['output_dir']}")

        # Evaluate trained policy
        print(f"\n  [R{round_id}] Evaluating trained policy on validation tasks...")
        from peft import PeftModel
        import torch as _torch

        trained_model, trained_tokenizer = _load_policy_model(policy_model_path)
        adapter_path = str(lora_output_dir)
        if (Path(adapter_path) / "adapter_config.json").exists():
            trained_model = PeftModel.from_pretrained(trained_model, adapter_path)
        if _torch.cuda.is_available():
            trained_model.cuda()

        verify_eval_dir = round_dir / "policy_eval"
        round_policy_metrics = _evaluate(
            trained_model, trained_tokenizer, env, val_tasks, config,
            policy_label=f"round_{round_id}", output_dir=verify_eval_dir,
        )
        print(f"  Round {round_id} policy: {round_policy_metrics.get('success_count', 0)}/{round_policy_metrics.get('num_episodes', 0)} success ({round_policy_metrics.get('task_success_rate', round_policy_metrics.get('success_rate', 0)):.1%})")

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
            "features": features,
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
    args = parser.parse_args()

    result = run_co_evolution(args.config, project_root=args.project_root, dry_run=args.dry_run, resume_from_round=args.resume_from_round)
    if result:
        rounds_completed = result.get("num_rounds_completed", 0)
        print(f"\nRounds completed: {rounds_completed}")
        print(f"Output directory: coevolution_run/")


if __name__ == "__main__":
    main()
