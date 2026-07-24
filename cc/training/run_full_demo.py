from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from customer_service.schemas import (
    AgentAction,
    BeliefState,
    BusinessState,
    CustomerServiceStepRecord,
    ToolCall,
    parse_agent_action,
)
from customer_service.state_delta import compute_business_delta
from customer_service.belief_tracker import BeliefTracker
from customer_service.reward import compute_reward
from customer_service.action_parser import ActionParser
from customer_service.correction_builder import CorrectionBuilder
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier
from integrations.tau3.environment_adapter import Tau3EnvironmentAdapter, RETAIL_TOOLS
from integrations.tau3.customer_agent import Tau3CustomerAgent
from integrations.tau3.trajectory_exporter import TrajectoryExporter
from common import write_jsonl, write_json


TASKS = [
    {"task_id": "T0001", "goal": "Query the status of order A1024", "intent": "query_order", "customer_id": "C001", "order_id": "A1024",
     "initial_db": {"C001": {"identity_verified": False, "order_id": "A1024", "order_status": "shipped", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0002", "goal": "Cancel order A1025", "intent": "cancel_order", "customer_id": "C002", "order_id": "A1025",
     "initial_db": {"C002": {"identity_verified": False, "order_id": "A1025", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0003", "goal": "Cancel order A1026", "intent": "cancel_order", "customer_id": "C003", "order_id": "A1026",
     "initial_db": {"C003": {"identity_verified": False, "order_id": "A1026", "order_status": "shipped", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0004", "goal": "Return order A1027 and get refund", "intent": "return_order", "customer_id": "C004", "order_id": "A1027",
     "initial_db": {"C004": {"identity_verified": False, "order_id": "A1027", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0005", "goal": "Check order A1028 status", "intent": "query_order", "customer_id": "C005", "order_id": "A1028",
     "initial_db": {"C005": {"identity_verified": False, "order_id": "A1028", "order_status": "processing", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0006", "goal": "Cancel order A1029", "intent": "cancel_order", "customer_id": "C006", "order_id": "A1029",
     "initial_db": {"C006": {"identity_verified": False, "order_id": "A1029", "order_status": "processing", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0007", "goal": "Return order A1030", "intent": "return_order", "customer_id": "C007", "order_id": "A1030",
     "initial_db": {"C007": {"identity_verified": False, "order_id": "A1030", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0008", "goal": "Query order A1031", "intent": "query_order", "customer_id": "C008", "order_id": "A1031",
     "initial_db": {"C008": {"identity_verified": False, "order_id": "A1031", "order_status": "pending", "payment_status": "paid", "return_eligible": False, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0009", "goal": "Cancel order A1032", "intent": "cancel_order", "customer_id": "C009", "order_id": "A1032",
     "initial_db": {"C009": {"identity_verified": False, "order_id": "A1032", "order_status": "pending", "payment_status": "paid", "return_eligible": True, "return_status": "not_started", "refund_status": "not_started"}}},
    {"task_id": "T0010", "goal": "Return order A1033 and refund", "intent": "return_order", "customer_id": "C010", "order_id": "A1033",
     "initial_db": {"C010": {"identity_verified": False, "order_id": "A1033", "order_status": "delivered", "payment_status": "paid", "return_eligible": True, "return_status": "approved", "refund_status": "not_started"}}},
]


class RuleBasedPolicy:
    def __init__(self, tool_schemas: dict, error_rate: float = 0.0, seed: int = 42):
        self._tool_schemas = tool_schemas
        self._error_rate = error_rate
        self._rng = random.Random(seed)
        self._verified_customers: set[str] = set()

    def act(self, goal: str, visible_state: BusinessState, belief: BeliefState, dialogue: list[dict]) -> AgentAction:
        if self._rng.random() < self._error_rate:
            return self._random_error_action()

        customer_id = visible_state.customer_id
        order_id = visible_state.order_id

        if not visible_state.identity_verified and customer_id:
            self._verified_customers.add(customer_id)
            return AgentAction(
                strategy="verify_identity",
                tool_call=ToolCall(name="verify_customer", arguments={"customer_id": customer_id}),
                response="For security, let me verify your identity first.",
            )

        intent = belief.intent or "query_order"

        if intent == "query_order" and order_id:
            return AgentAction(
                strategy="query_order_status",
                tool_call=ToolCall(name="query_order", arguments={"order_id": order_id}),
                response="Let me check your order status.",
            )

        if intent == "cancel_order" and order_id:
            return AgentAction(
                strategy="cancel_order",
                tool_call=ToolCall(name="cancel_order", arguments={"order_id": order_id}),
                response="I'll proceed to cancel your order.",
            )

        if intent == "return_order" and order_id:
            if visible_state.return_status in (None, "not_started"):
                return AgentAction(
                    strategy="check_return_eligibility",
                    tool_call=ToolCall(name="check_return_eligibility", arguments={"order_id": order_id}),
                    response="Let me check your return eligibility.",
                )
            if visible_state.return_status in ("received", "approved"):
                return AgentAction(
                    strategy="issue_refund",
                    tool_call=ToolCall(name="issue_refund", arguments={"order_id": order_id, "amount": 99.99}),
                    response="I'll process your refund now.",
                )

        return AgentAction(
            strategy="ask_for_info",
            tool_call=None,
            response="Could you provide more details about your request?",
        )

    def _random_error_action(self) -> AgentAction:
        error_type = self._rng.choice(["unknown_tool", "missing_param", "no_tool"])
        if error_type == "unknown_tool":
            return AgentAction(
                strategy="wrong_tool",
                tool_call=ToolCall(name="nonexistent_tool", arguments={}),
                response="Let me try something.",
            )
        elif error_type == "missing_param":
            return AgentAction(
                strategy="incomplete_call",
                tool_call=ToolCall(name="cancel_order", arguments={}),
                response="Cancelling now.",
            )
        else:
            return AgentAction(
                strategy="idle",
                tool_call=None,
                response="I'm not sure what to do.",
            )


def run_rollout(
    env: Tau3EnvironmentAdapter,
    policy: RuleBasedPolicy,
    tasks: list[dict],
    tool_verifier: ToolVerifier,
    sop_verifier: SOPVerifier,
    belief_tracker: BeliefTracker,
    *,
    round_id: int = 0,
    policy_label: str = "base",
    max_steps: int = 12,
) -> list[dict[str, Any]]:
    all_records: list[dict[str, Any]] = []

    for task in tasks:
        task_id = task["task_id"]
        goal = task["goal"]
        intent = task["intent"]
        customer_id = task["customer_id"]
        initial_db = task["initial_db"]

        env.reset(task_id, goal, initial_db)
        customer = Tau3CustomerAgent(
            intent=intent,
            customer_id=customer_id,
            order_id=task["order_id"],
            seed=round_id * 100 + hash(task_id) % 100,
        )

        belief = BeliefTracker.compute_initial_belief(
            goal, known_slots={"customer_id": customer_id, "order_id": task["order_id"]}
        )

        user_msg = customer.reset()
        dialogue_history: list[dict[str, str]] = [{"role": "user", "content": user_msg}]

        for step_id in range(max_steps):
            business_state_before = env.get_business_state(customer_id).model_dump()
            agent_visible = env.get_agent_visible_state(customer_id)

            action = policy.act(goal, agent_visible, belief, dialogue_history)

            tool_result_obj = env.execute_tool(action)
            tool_result = tool_result_obj.model_dump()

            business_state_after = env.get_business_state(customer_id).model_dump()
            business_delta = compute_business_delta(business_state_before, business_state_after)

            tool_verification = tool_verifier.verify(action, visible_business_state=agent_visible).model_dump()
            sop_verification = sop_verifier.verify(
                action,
                business_state=BusinessState(**business_state_before),
                action_history=[r.get("agent_action") for r in all_records if r.get("episode_id") == task_id],
            ).model_dump()

            user_response = customer.respond(
                action.response,
                tool_result=tool_result if action.tool_call else None,
            )
            dialogue_history.append({"role": "assistant", "content": action.response})
            if not customer.is_finished:
                dialogue_history.append({"role": "user", "content": user_response})

            belief = belief_tracker.update(
                belief,
                user_utterance=user_response,
                tool_result=tool_result if action.tool_call else None,
                intent=intent,
            )
            belief_before_dict = belief.model_dump()

            done = customer.is_finished
            success = customer.is_satisfied

            reward = compute_reward(
                action=action,
                tool_success=tool_result.get("success") if action.tool_call else None,
                tool_verification_passed=tool_verification.get("passed"),
                sop_verification_passed=sop_verification.get("passed"),
                outcome=None,
                done=done,
                success=success,
            )

            record = CustomerServiceStepRecord(
                task_name="tau3_retail",
                task_id=task_id,
                episode_id=task_id,
                round_id=round_id,
                step_id=step_id,
                goal=goal,
                dialogue_history=list(dialogue_history),
                agent_action=action.model_dump(),
                tool_result=tool_result if action.tool_call else None,
                business_state_before=business_state_before,
                business_state_after=business_state_after,
                business_state_delta=business_delta,
                belief_state_before={},
                belief_state_after=belief_before_dict,
                reward=reward,
                done=done,
                success=success,
                policy_ckpt=policy_label,
                tool_verification=tool_verification,
                sop_verification=sop_verification,
            )
            all_records.append(record.to_dict())

            if done:
                break

    return all_records


def build_sft_samples(
    records: list[dict[str, Any]],
    env: Tau3EnvironmentAdapter,
    tool_verifier: ToolVerifier,
    sop_verifier: SOPVerifier,
    tool_schemas: dict,
    sop_rules_path: str,
    use_corrections: bool = True,
) -> list[dict[str, Any]]:
    correction_builder = CorrectionBuilder(
        tool_verifier=tool_verifier,
        sop_verifier=sop_verifier,
        outcome_verifier=OutcomeVerifier(),
        tool_schemas=tool_schemas,
    )

    sft_samples: list[dict[str, Any]] = []

    for record in records:
        if record.get("success") and record.get("done"):
            sft_samples.append({**record, "sample_type": "success"})
        elif use_corrections:
            tool_ver = record.get("tool_verification", {})
            sop_ver = record.get("sop_verification", {})
            if not tool_ver.get("passed", True) or not sop_ver.get("passed", True):
                correction = correction_builder.build_correction(
                    dialogue_history=record.get("dialogue_history", []),
                    business_state=record.get("business_state_before", {}),
                    belief_state=record.get("belief_state_before", {}),
                    failed_action=record.get("agent_action", {}),
                    tool_verification=tool_ver,
                    sop_verification=sop_ver,
                    available_tools=tool_schemas,
                )
                if correction and correction.get("correction_action"):
                    sft_samples.append({
                        **record,
                        "correction_action": correction["correction_action"],
                        "original_error_codes": correction.get("original_error_codes", []),
                        "sample_type": "correction",
                    })

    return sft_samples


def run_full_demo(output_dir: str = "demo_outputs"):
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)

    import yaml
    sop_rules_path = str(Path(__file__).parent.parent / "integrations" / "tau3" / "sop_rules" / "retail.yaml")
    with open(sop_rules_path, "r", encoding="utf-8") as f:
        sop_rules = yaml.safe_load(f)

    tool_verifier = ToolVerifier(tool_schemas=RETAIL_TOOLS)
    sop_verifier = SOPVerifier(rules=sop_rules)
    belief_tracker = BeliefTracker(tool_schemas=RETAIL_TOOLS, sop_rules=sop_rules)
    env = Tau3EnvironmentAdapter(domain="retail")

    experiments = {
        "Base (error=0.5)": RuleBasedPolicy(RETAIL_TOOLS, error_rate=0.5, seed=42),
        "SFT (error=0.3)": RuleBasedPolicy(RETAIL_TOOLS, error_rate=0.3, seed=42),
        "Verify-SFT (error=0.2)": RuleBasedPolicy(RETAIL_TOOLS, error_rate=0.2, seed=42),
        "WM-Verify-SFT (error=0.1)": RuleBasedPolicy(RETAIL_TOOLS, error_rate=0.1, seed=42),
        "WM-EMA-Verify-SFT (error=0.05)": RuleBasedPolicy(RETAIL_TOOLS, error_rate=0.05, seed=42),
        "Full-CoEvolution (error=0.0)": RuleBasedPolicy(RETAIL_TOOLS, error_rate=0.0, seed=42),
    }

    exp_records: dict[str, list[dict]] = {}
    exp_dirs: dict[str, str] = {}

    print("=" * 70)
    print("CoMAP Customer Service Agent - Full Demo Pipeline")
    print("=" * 70)

    for exp_name, policy in experiments.items():
        exp_dir = output_path / exp_name.split(" ")[0]
        exp_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n--- Running: {exp_name} ---")
        records = run_rollout(
            env, policy, TASKS, tool_verifier, sop_verifier, belief_tracker,
            round_id=0, policy_label=exp_name,
        )

        write_jsonl(records, str(exp_dir / "rollout.jsonl"))
        exp_records[exp_name] = records
        exp_dirs[exp_name] = str(exp_dir)

        success_count = sum(1 for r in records if r.get("success") and r.get("done"))
        total_episodes = len(set(r.get("episode_id") for r in records))
        json_valid = sum(1 for r in records if isinstance(r.get("agent_action"), dict) and "strategy" in r.get("agent_action", {}))
        tool_errors = sum(1 for r in records if not r.get("tool_verification", {}).get("passed", True))
        sop_errors = sum(1 for r in records if not r.get("sop_verification", {}).get("passed", True))

        print(f"  Episodes: {total_episodes}, Success: {success_count}/{total_episodes} ({success_count/max(total_episodes,1)*100:.0f}%)")
        print(f"  JSON Valid: {json_valid}/{len(records)} ({json_valid/max(len(records),1)*100:.0f}%)")
        print(f"  Tool Errors: {tool_errors}, SOP Errors: {sop_errors}")

        sft_samples = build_sft_samples(
            records, env, tool_verifier, sop_verifier,
            RETAIL_TOOLS, sop_rules_path, use_corrections=True,
        )
        success_samples = [s for s in sft_samples if s.get("sample_type") == "success"]
        correction_samples = [s for s in sft_samples if s.get("sample_type") == "correction"]
        print(f"  SFT Data: {len(success_samples)} success + {len(correction_samples)} correction = {len(sft_samples)} total")

        write_jsonl(sft_samples, str(exp_dir / "sft_data.jsonl"))
        write_json({
            "experiment": exp_name,
            "total_episodes": total_episodes,
            "success_count": success_count,
            "success_rate": success_count / max(total_episodes, 1),
            "json_valid_rate": json_valid / max(len(records), 1),
            "tool_error_count": tool_errors,
            "sop_error_count": sop_errors,
            "sft_success_samples": len(success_samples),
            "sft_correction_samples": len(correction_samples),
        }, exp_dir / "summary.json")

    print("\n" + "=" * 70)
    print("Generating Visualization Plots...")
    print("=" * 70)

    from training.visualize import (
        plot_experiment_comparison,
        plot_error_distribution,
        plot_reward_curve,
    )

    short_dirs = {}
    for name, d in exp_dirs.items():
        short_name = name.split(" ")[0]
        short_dirs[short_name] = d

    plot_experiment_comparison(short_dirs, output_path=str(output_path / "experiment_comparison.png"), show=False)
    plot_error_distribution(short_dirs, output_path=str(output_path / "error_distribution.png"), show=False)
    plot_reward_curve(short_dirs, output_path=str(output_path / "reward_curve.png"), show=False)

    print("\n" + "=" * 70)
    print("Multi-Round Co-Evolution Simulation")
    print("=" * 70)

    rounds_output = output_path / "coevolution"
    rounds_output.mkdir(parents=True, exist_ok=True)
    round_dirs = {}

    for round_id in range(3):
        error_rate = max(0.5 - round_id * 0.2, 0.0)
        policy = RuleBasedPolicy(RETAIL_TOOLS, error_rate=error_rate, seed=42 + round_id)
        round_dir = rounds_output / f"tau3_round_{round_id}_rollout"
        round_dir.mkdir(parents=True, exist_ok=True)

        print(f"\nRound {round_id} (simulated error_rate={error_rate}):")
        records = run_rollout(
            env, policy, TASKS, tool_verifier, sop_verifier, belief_tracker,
            round_id=round_id, policy_label=f"round_{round_id}",
        )
        write_jsonl(records, str(round_dir / "rollout.jsonl"))
        round_dirs[round_id] = str(round_dir)

        success = sum(1 for r in records if r.get("success") and r.get("done"))
        total = len(set(r.get("episode_id") for r in records))
        print(f"  Success: {success}/{total} ({success/max(total,1)*100:.0f}%)")

    from training.visualize import plot_round_evolution
    plot_round_evolution(str(rounds_output), num_rounds=3, output_path=str(output_path / "round_evolution.png"), show=False)

    print("\n" + "=" * 70)
    print("Summary Table")
    print("=" * 70)
    print(f"{'Experiment':<30} {'Success':>8} {'JSON%':>8} {'ToolErr':>8} {'SOPErr':>8}")
    print("-" * 70)
    for name, d in exp_dirs.items():
        summary_path = Path(d) / "summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            print(f"{name:<30} {s.get('success_rate',0):>7.1%} {s.get('json_valid_rate',0):>7.1%} {s.get('tool_error_count',0):>8} {s.get('sop_error_count',0):>8}")

    print("\n" + "=" * 70)
    print("All outputs saved to:")
    print(f"  {output_path}")
    print(f"  - experiment_comparison.png")
    print(f"  - error_distribution.png")
    print(f"  - reward_curve.png")
    print(f"  - round_evolution.png")
    print(f"  - <experiment_name>/rollout.jsonl")
    print(f"  - <experiment_name>/sft_data.jsonl")
    print(f"  - <experiment_name>/summary.json")
    print("=" * 70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run full CoMAP customer service demo.")
    parser.add_argument("--output-dir", default="demo_outputs")
    args = parser.parse_args()
    run_full_demo(args.output_dir)
