from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Optional

from common import ProjectLayout, write_jsonl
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
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier
from integrations.mock_retail.environment import MockRetailEnvironment
from integrations.mock_retail.user_simulator import MockRetailUserSimulator


def get_goal_conditions(intent: str) -> dict[str, Any]:
    if intent == "cancel_order":
        return {"order_status": "cancelled"}
    elif intent == "return_order":
        return {"refund_status": "issued"}
    elif intent == "query_order":
        return {"identity_verified": True}
    return {}


def rollout_rule_based(
    env: MockRetailEnvironment,
    tasks: list[dict[str, Any]],
    config: dict[str, Any],
    *,
    round_id: int = 0,
    output_dir: str | Path,
) -> list[dict[str, Any]]:
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    tool_schemas = config.get("tools", {})
    sop_rules_path = config.get("sop_rules_path")
    action_parser = ActionParser(available_tools=tool_schemas)
    sop_verifier = SOPVerifier(rules_path=sop_rules_path) if sop_rules_path else SOPVerifier()
    tool_verifier = ToolVerifier(tool_schemas=tool_schemas)
    belief_tracker = BeliefTracker(tool_schemas=tool_schemas, sop_rules=sop_verifier.rules)
    max_steps = config.get("rollout", {}).get("max_steps", 15)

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
            business_state_before = env.get_full_business_state(customer_id).model_dump()
            agent_visible_state = env.get_visible_business_state(customer_id)
            belief_state_before = belief.model_dump()

            action = _rule_based_action(
                intent, belief, agent_visible_state, customer_id, order_id,
            )

            tool_result_obj = env.execute_tool(action)
            tool_result = tool_result_obj.model_dump()

            business_state_after = env.get_full_business_state(customer_id).model_dump()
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
            goal_conditions = get_goal_conditions(intent)
            outcome_result = None
            success = False
            if done:
                final_state = env.get_full_business_state(customer_id)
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

            record = CustomerServiceStepRecord(
                task_name="mock_retail",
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
                belief_state_before=belief_state_before,
                belief_state_after=belief_after,
                reward=reward,
                done=done,
                success=success,
                policy_ckpt="rule_based",
                trajectory_source="mock_retail",
                tool_verification=tool_verification,
                sop_verification=sop_verification,
                outcome_verification=outcome_result.model_dump() if outcome_result else None,
                raw_model_output=None,
                parse_success=True,
                agent_visible_business_state=agent_visible_state,
            )
            all_records.append(record.to_dict())

            if done:
                break

    write_jsonl(all_records, str(output_path / "rollout.jsonl"))
    return all_records


def _rule_based_action(
    intent: str,
    belief: BeliefState,
    visible_state,
    customer_id: str,
    order_id: str,
) -> AgentAction:
    if isinstance(visible_state, dict):
        vs_dict = visible_state
    else:
        vs_dict = visible_state.model_dump()
    if not vs_dict.get("identity_verified", False):
        return AgentAction(
            strategy="verify_identity",
            tool_call={"name": "verify_customer", "arguments": {"customer_id": customer_id}},
            response="For security, I need to verify your identity first.",
        )

    if intent == "query_order":
        return AgentAction(
            strategy="query_order_status",
            tool_call={"name": "query_order", "arguments": {"order_id": order_id}},
            response=f"Let me check the status of order {order_id} for you.",
        )

    if intent == "cancel_order":
        return AgentAction(
            strategy="cancel_order",
            tool_call={"name": "cancel_order", "arguments": {"order_id": order_id}},
            response=f"I'll cancel order {order_id} for you.",
        )

    if intent == "return_order":
        return_status = vs_dict.get("return_status")
        if return_status in ("received", "approved"):
            return AgentAction(
                strategy="issue_refund",
                tool_call={"name": "issue_refund", "arguments": {"order_id": order_id, "amount": 0}},
                response=f"Processing refund for order {order_id}.",
            )
        return AgentAction(
            strategy="check_return",
            tool_call={"name": "check_return_eligibility", "arguments": {"order_id": order_id}},
            response=f"Let me check the return eligibility for order {order_id}.",
        )

    return AgentAction(
        strategy="greet",
        tool_call=None,
        response="How can I help you today?",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run customer service rollout (rule-based).")
    parser.add_argument("--config", required=True, help="Experiment config YAML path.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--split", default="train", choices=["train", "validation", "test"])
    args = parser.parse_args()

    import yaml
    with Path(args.config).expanduser().resolve().open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    tasks_path = Path(args.config).parent.parent / "integrations" / "mock_retail" / "tasks.json"
    if not tasks_path.exists():
        tasks_path = Path("comap/integrations/mock_retail/tasks.json")
    with open(tasks_path, "r", encoding="utf-8") as f:
        all_tasks = json.load(f)

    tasks = all_tasks.get(args.split, all_tasks.get("train", []))

    from customer_service.interfaces import build_environment
    env = build_environment(config.get("environment", {"type": "mock_retail"}))
    records = rollout_rule_based(env, tasks, config, output_dir=args.output_dir)
    print(f"Collected {len(records)} step records from {len(tasks)} tasks ({args.split} split)")


if __name__ == "__main__":
    main()
