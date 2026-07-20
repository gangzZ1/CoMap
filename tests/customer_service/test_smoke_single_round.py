from __future__ import annotations

import json
from pathlib import Path

import pytest

from customer_service.schemas import AgentAction, BeliefState, BusinessState, ToolCall
from customer_service.action_parser import ActionParser
from customer_service.belief_tracker import BeliefTracker
from customer_service.correction_builder import CorrectionBuilder
from customer_service.reward import compute_reward
from customer_service.state_delta import compute_business_delta
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier
from integrations.tau3.environment_adapter import Tau3EnvironmentAdapter, RETAIL_TOOLS
from integrations.tau3.customer_agent import Tau3CustomerAgent
from common import write_jsonl, read_jsonl


SAMPLE_DB = {
    "C008": {
        "identity_verified": False,
        "order_id": "A1024",
        "order_status": "pending",
        "payment_status": "paid",
        "return_eligible": True,
        "return_status": "not_started",
        "refund_status": "not_started",
    }
}

SOP_RULES = {
    "cancel_order": {
        "preconditions": {"identity_verified": True, "order_status": {"in": ["pending", "processing"]}},
        "required_before": ["verify_customer"],
    },
}


class RulePolicy:
    def act(self, goal, visible_state, belief, dialogue):
        cid = visible_state.customer_id
        oid = visible_state.order_id
        if not visible_state.identity_verified and cid:
            return AgentAction(strategy="verify", tool_call=ToolCall(name="verify_customer", arguments={"customer_id": cid}), response="Verifying.")
        intent = belief.intent or "query_order"
        if intent == "cancel_order" and oid:
            return AgentAction(strategy="cancel", tool_call=ToolCall(name="cancel_order", arguments={"order_id": oid}), response="Cancelling.")
        if intent == "query_order" and oid:
            return AgentAction(strategy="query", tool_call=ToolCall(name="query_order", arguments={"order_id": oid}), response="Querying.")
        return AgentAction(strategy="ask", tool_call=None, response="How can I help?")


class TestSingleRoundSmoke:
    def test_full_verify_sft_loop(self, tmp_path):
        env = Tau3EnvironmentAdapter()
        tool_verifier = ToolVerifier(tool_schemas=RETAIL_TOOLS)
        sop_verifier = SOPVerifier(rules=SOP_RULES)
        belief_tracker = BeliefTracker(tool_schemas=RETAIL_TOOLS, sop_rules=SOP_RULES)
        policy = RulePolicy()

        tasks = [
            {"task_id": "T001", "goal": "Cancel order A1024", "intent": "cancel_order", "customer_id": "C008", "order_id": "A1024"},
        ]

        all_records = []
        for task in tasks:
            env.reset(task["task_id"], task["goal"], SAMPLE_DB)
            customer = Tau3CustomerAgent(intent=task["intent"], customer_id=task["customer_id"], order_id=task["order_id"], seed=42)
            belief = BeliefTracker.compute_initial_belief(task["goal"], known_slots={"customer_id": task["customer_id"], "order_id": task["order_id"]})
            user_msg = customer.reset()
            dialogue = [{"role": "user", "content": user_msg}]

            for step_id in range(10):
                bs_before = env.get_business_state(task["customer_id"]).model_dump()
                vis = env.get_agent_visible_state(task["customer_id"])
                belief_before = belief.model_dump()

                action = policy.act(task["goal"], vis, belief, dialogue)
                tool_result = env.execute_tool(action)
                tool_result_dict = tool_result.model_dump()

                bs_after = env.get_business_state(task["customer_id"]).model_dump()
                bs_delta = compute_business_delta(bs_before, bs_after)

                tool_ver = tool_verifier.verify(action, visible_business_state=vis).model_dump()
                sop_ver = sop_verifier.verify(action, business_state=BusinessState(**bs_before)).model_dump()

                user_resp = customer.respond(action.response, tool_result=tool_result_dict if action.tool_call else None)
                dialogue.append({"role": "assistant", "content": action.response})
                if not customer.is_finished:
                    dialogue.append({"role": "user", "content": user_resp})

                belief = belief_tracker.update(belief, user_utterance=user_resp, tool_result=tool_result_dict if action.tool_call else None, intent=task["intent"])
                belief_after = belief.model_dump()

                done = customer.is_finished
                outcome_result = None
                success = False
                if done:
                    goal_conditions = {"order_status": "cancelled"}
                    ov = OutcomeVerifier()
                    ov.register_task_goal(task["task_id"], goal_conditions)
                    outcome_result = ov.verify(task["task_id"], env.get_business_state(task["customer_id"]))
                    success = outcome_result.task_success

                reward = compute_reward(action=action, tool_success=tool_result_dict.get("success") if action.tool_call else None, tool_verification_passed=tool_ver.get("passed"), sop_verification_passed=sop_ver.get("passed"), outcome=outcome_result, done=done, success=success)

                record = {
                    "task_id": task["task_id"], "episode_id": task["task_id"], "step_id": step_id,
                    "goal": task["goal"], "dialogue_history": dialogue,
                    "agent_action": action.model_dump(), "tool_result": tool_result_dict if action.tool_call else None,
                    "business_state_before": bs_before, "business_state_after": bs_after, "business_state_delta": bs_delta,
                    "belief_state_before": belief_before, "belief_state_after": belief_after,
                    "reward": reward, "done": done, "success": success,
                    "tool_verification": tool_ver, "sop_verification": sop_ver,
                    "outcome_verification": outcome_result.model_dump() if outcome_result else None,
                    "correction_action": None,
                }
                all_records.append(record)
                if done:
                    break

        assert len(all_records) > 0
        assert any(r["done"] for r in all_records)

        final_record = [r for r in all_records if r["done"]][0]
        assert final_record["success"] is True
        assert final_record["outcome_verification"]["task_success"] is True

        for r in all_records:
            assert isinstance(r["belief_state_before"], dict)
            assert "intent" in r["belief_state_before"]
            assert isinstance(r["belief_state_after"], dict)
            assert "intent" in r["belief_state_after"]

        write_jsonl(all_records, str(tmp_path / "rollout.jsonl"))

        sft_records = []
        correction_builder = CorrectionBuilder(
            tool_verifier=tool_verifier, sop_verifier=sop_verifier,
            outcome_verifier=OutcomeVerifier(), tool_schemas=RETAIL_TOOLS,
        )
        for r in all_records:
            if r["success"] and r["done"]:
                sft_records.append({**r, "sample_type": "success"})
            elif not r.get("tool_verification", {}).get("passed", True) or not r.get("sop_verification", {}).get("passed", True):
                correction = correction_builder.build_correction(
                    dialogue_history=r["dialogue_history"],
                    business_state=r["business_state_before"],
                    belief_state=r["belief_state_before"],
                    failed_action=r["agent_action"],
                    tool_verification=r["tool_verification"],
                    sop_verification=r["sop_verification"],
                    available_tools=RETAIL_TOOLS,
                )
                if correction and correction.get("correction_action"):
                    saved = env.export_state()
                    env.import_state({"db": r["business_state_before"], "step_count": 0, "finished": False, "task_id": r["task_id"], "goal": r["goal"]})
                    corr_action, parse_err = __import__("customer_service.schemas", fromlist=["parse_agent_action"]).parse_agent_action(json.dumps(correction["correction_action"]))
                    if not parse_err:
                        corr_result = env.execute_tool(corr_action)
                        verified = corr_result.success
                        if verified:
                            sft_records.append({**r, "correction_action": correction["correction_action"], "sample_type": "correction", "correction_verified": True})
                    env.import_state(saved)

        assert len(sft_records) > 0
        for s in sft_records:
            if s["sample_type"] == "correction":
                assert s["correction_action"] is not None
                assert s["correction_action"] != s["agent_action"]

        write_jsonl(sft_records, str(tmp_path / "sft_data.jsonl"))
        reloaded = list(read_jsonl(str(tmp_path / "sft_data.jsonl")))
        assert len(reloaded) == len(sft_records)
