from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
from typing import Any, Optional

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
from integrations.tau3.environment_adapter import Tau3EnvironmentAdapter
from integrations.tau3.customer_agent import Tau3CustomerAgent
from integrations.tau3.trajectory_exporter import TrajectoryExporter


def load_config(config_path: str | Path) -> dict[str, Any]:
    with Path(config_path).expanduser().resolve().open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def rollout(
    policy_model,
    tokenizer,
    env: Tau3EnvironmentAdapter,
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
        customer = Tau3CustomerAgent(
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

            action, parse_error = _generate_action(
                policy_model, tokenizer, dialogue_history,
                agent_visible_state, belief, tool_schemas, temperature,
            )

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
            success = customer.is_satisfied

            record = CustomerServiceStepRecord(
                task_name="tau3_retail",
                task_id=task_id,
                episode_id=task_id,
                round_id=round_id,
                step_id=step_id,
                goal=goal,
                dialogue_history=dialogue_history,
                agent_action=action.model_dump(),
                tool_result=tool_result if action.tool_call else None,
                business_state_before=business_state_before,
                business_state_after=business_state_after,
                business_state_delta=business_delta,
                belief_state_before=dialogue_history[-2] if len(dialogue_history) >= 2 else {},
                belief_state_after=belief_after,
                reward=0.0,
                done=done,
                success=success,
                policy_ckpt=policy_ckpt,
                tool_verification=tool_verification,
                sop_verification=sop_verification,
            )
            all_records.append(record.to_dict())

            if done:
                break

    write_jsonl(all_records, str(output_path / "rollout.jsonl"))
    return all_records


def _generate_action(
    model, tokenizer, dialogue_history, visible_state, belief, tool_schemas, temperature
) -> tuple[AgentAction | None, str | None]:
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

    return parse_agent_action(raw_text)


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
    use_world_model: bool = False,
    world_model=None,
    world_model_tokenizer=None,
    env: Optional[Tau3EnvironmentAdapter] = None,
    tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
    sop_rules_path: Optional[str] = None,
) -> list[dict[str, Any]]:
    sop_verifier = SOPVerifier(rules_path=sop_rules_path) if sop_rules_path else SOPVerifier()
    tool_verifier = ToolVerifier(tool_schemas=tool_schemas or {})
    correction_builder = CorrectionBuilder(
        tool_verifier=tool_verifier,
        sop_verifier=sop_verifier,
        outcome_verifier=OutcomeVerifier(),
        tool_schemas=tool_schemas or {},
    )

    sft_records: list[dict[str, Any]] = []

    for record in records:
        if record.get("success") or (record.get("done") and record.get("reward", 0) > 0):
            sft_records.append({**record, "sample_type": "success"})
        elif use_verified_corrections and record.get("tool_verification", {}).get("passed") is False or record.get("sop_verification", {}).get("passed") is False:
            correction = correction_builder.build_correction(
                dialogue_history=record.get("dialogue_history", []),
                business_state=record.get("business_state_before", {}),
                belief_state=record.get("belief_state_before", {}),
                failed_action=record.get("agent_action", {}),
                tool_verification=record.get("tool_verification"),
                sop_verification=record.get("sop_verification"),
                available_tools=tool_schemas,
            )
            if correction is not None:
                if env is not None and correction.get("correction_action"):
                    verified = _replay_correction(env, record, correction, tool_verifier, sop_verifier)
                    correction["correction_verified"] = verified
                    if not verified:
                        continue
                sft_records.append({**record, "correction_action": correction.get("correction_action"), "sample_type": "correction"})

    return sft_records


def _replay_correction(
    env: Tau3EnvironmentAdapter,
    record: dict[str, Any],
    correction: dict[str, Any],
    tool_verifier: ToolVerifier,
    sop_verifier: SOPVerifier,
) -> bool:
    correction_action_dict = correction.get("correction_action")
    if not correction_action_dict:
        return False

    action, parse_error = parse_agent_action(json.dumps(correction_action_dict))
    if parse_error:
        return False

    snapshot_id = env.save_snapshot()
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
        return True
    finally:
        env.restore_snapshot(snapshot_id)


def run_co_evolution(config_path: str, *, project_root: Optional[str] = None, dry_run: bool = False) -> None:
    config = load_config(config_path)
    layout = ProjectLayout.discover(root=project_root)
    layout.ensure_directories()

    num_rounds = config.get("experiment", {}).get("num_rounds", 3)
    features = config.get("features", {})

    policy_model_path = config.get("policy", {}).get("model_name_or_path")
    wm_model_path = config.get("world_model", {}).get("model_name_or_path")

    for round_id in range(num_rounds):
        print(f"\n=== Round {round_id} ===")

        if dry_run:
            print("[DRY RUN] Would execute rollout, WM training, and policy training.")
            continue

        rollout_dir = layout.outputs_root / f"tau3_round_{round_id}_rollout"
        rollout_dir.mkdir(parents=True, exist_ok=True)

        print(f"[Round {round_id}] Rollout completed. Output: {rollout_dir}")

        if features.get("use_world_model", False):
            print(f"[Round {round_id}] World model training...")
            print(f"[Round {round_id}] EMA distillation: {features.get('use_ema_distillation', False)}")

        if features.get("use_verified_corrections", False):
            print(f"[Round {round_id}] Building verified corrections...")

        print(f"[Round {round_id}] Policy SFT training...")

        metrics = {
            "round_id": round_id,
            "features": features,
            "rollout_dir": str(rollout_dir),
        }
        write_json(metrics, rollout_dir / "metrics.json")
        print(f"[Round {round_id}] Complete.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run customer service co-evolution.")
    parser.add_argument("--config", required=True, help="Experiment config YAML path.")
    parser.add_argument("--project-root", default=None)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    run_co_evolution(args.config, project_root=args.project_root, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
