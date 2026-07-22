from __future__ import annotations

import json
import logging
from typing import Any, Optional

import torch
from torch.utils.data import Dataset

from common import read_jsonl

logger = logging.getLogger(__name__)

WORLD_MODEL_PROMPT_TEMPLATE = """You are a dual-space world model for a customer service system. Given the current dialogue, business state, belief state, and a candidate action, predict the outcome.

Input:
Task goal: {goal}
Dialogue history: {dialogue_history}
Business state before: {business_state_before}
Belief state before: {belief_state_before}
Candidate action: {candidate_action}
Available tools: {available_tools}

Instruction: Predict the business state change, belief state change, and next user action after the candidate action is executed. Output a single JSON object.

Output format:
{output_schema}
"""

OUTPUT_SCHEMA = json.dumps(
    {
        "tool_success": True,
        "business_delta": {},
        "belief_transition": {
            "intent": "str",
            "known_slots_added": {},
            "missing_slots": [],
            "commitment": "str",
            "unresolved_issues": [],
        },
        "next_user_act": "str",
        "goal_progress": 0.0,
        "terminal_success_probability": 0.0,
        "business_risk": 0.0,
    },
    indent=2,
)


def build_world_model_prompt(
    *,
    goal: str,
    dialogue_history: list[dict[str, str]],
    business_state_before: dict[str, Any],
    belief_state_before: dict[str, Any],
    candidate_action: dict[str, Any],
    available_tools: dict[str, Any],
) -> str:
    dialogue_text = "\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in dialogue_history
    )
    return WORLD_MODEL_PROMPT_TEMPLATE.format(
        goal=goal,
        dialogue_history=dialogue_text,
        business_state_before=json.dumps(business_state_before, sort_keys=True),
        belief_state_before=json.dumps(belief_state_before, sort_keys=True),
        candidate_action=json.dumps(candidate_action, sort_keys=True),
        available_tools=json.dumps(sorted(available_tools.keys())),
        output_schema=OUTPUT_SCHEMA,
    )


def build_world_model_target(
    *,
    tool_success: bool,
    business_delta: dict[str, Any],
    belief_after: dict[str, Any],
    belief_before: dict[str, Any],
    next_user_act: Optional[str],
    goal_progress: float = 0.0,
    terminal_success_probability: float = 0.0,
    business_risk: float = 0.0,
) -> str:
    known_slots_added = {
        k: v for k, v in belief_after.get("known_slots", {}).items()
        if k not in belief_before.get("known_slots", {})
    }
    target = {
        "tool_success": tool_success,
        "business_delta": business_delta,
        "belief_transition": {
            "intent": belief_after.get("intent"),
            "known_slots_added": known_slots_added,
            "missing_slots": belief_after.get("missing_slots", []),
            "commitment": belief_after.get("commitment", "unknown"),
            "unresolved_issues": belief_after.get("unresolved_issues", []),
        },
        "next_user_act": next_user_act,
        "goal_progress": goal_progress,
        "terminal_success_probability": terminal_success_probability,
        "business_risk": business_risk,
    }
    return json.dumps(target, sort_keys=True, ensure_ascii=False)


class CustomerServiceWorldModelDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        *,
        max_prompt_length: int = 2048,
        max_target_length: int = 256,
    ):
        self.tokenizer = tokenizer
        self.max_prompt_length = max_prompt_length
        self.max_target_length = max_target_length
        raw_records = read_jsonl(jsonl_path)
        self.examples = []
        for record in raw_records:
            example = self._encode_record(record)
            if example is not None:
                self.examples.append(example)

    def _encode_record(self, record: dict[str, Any]) -> Optional[dict[str, torch.Tensor]]:
        core_fields = ["business_state_before", "business_state_after", "belief_state_before", "belief_state_after"]
        missing_fields = [f for f in core_fields if not record.get(f)]
        if missing_fields:
            logger.warning("Skipping record %s/%s: missing core fields %s",
                           record.get("task_id", ""), record.get("step_id", ""), missing_fields)
            return None

        visible_state = record.get("agent_visible_business_state")
        if visible_state is None:
            full_state = record.get("business_state_before", {})
            visible_state = {k: v for k, v in full_state.items() if k != "return_eligible"}

        prompt = build_world_model_prompt(
            goal=record.get("goal", ""),
            dialogue_history=record.get("dialogue_history", []),
            business_state_before=visible_state,
            belief_state_before=record.get("belief_state_before", {}),
            candidate_action=record.get("agent_action", {}),
            available_tools=record.get("available_tools", {}),
        )

        goal_progress = record.get("goal_progress", 0.0)
        if goal_progress == 0.0:
            outcome_ver = record.get("outcome_verification")
            if outcome_ver and isinstance(outcome_ver, dict):
                goal_progress = outcome_ver.get("goal_progress", 0.0)

        terminal_success_probability = 0.0
        if record.get("done") and record.get("success"):
            terminal_success_probability = 1.0

        business_risk = record.get("business_risk", 0.0)
        if business_risk == 0.0:
            side_effects = record.get("side_effects", [])
            if not side_effects and record.get("outcome_verification"):
                side_effects = record.get("outcome_verification", {}).get("side_effects", [])
            has_irreversible = any("order_status" in s or "refund_status" in s for s in side_effects)
            sop_failed = not record.get("sop_verification", {}).get("passed", True)
            tool_failed_high_risk = (
                record.get("tool_result", {}).get("success") is False
                and (record.get("agent_action", {}).get("tool_call") or {}).get("name", "")
                in ("cancel_order", "issue_refund")
            )
            if has_irreversible or sop_failed or tool_failed_high_risk:
                business_risk = 1.0

        target = build_world_model_target(
            tool_success=(record.get("tool_result") or {}).get("success", False),
            business_delta=record.get("business_state_delta", {}),
            belief_after=record.get("belief_state_after", {}),
            belief_before=record.get("belief_state_before", {}),
            next_user_act=(record.get("belief_state_after") or {}).get("next_user_act"),
            goal_progress=goal_progress,
            terminal_success_probability=terminal_success_probability,
            business_risk=business_risk,
        )

        prompt_ids = self.tokenizer.encode(
            prompt, add_special_tokens=False, truncation=True, max_length=self.max_prompt_length
        )
        target_ids = self.tokenizer.encode(
            target, add_special_tokens=False, truncation=True, max_length=self.max_target_length
        )

        eos = self.tokenizer.eos_token_id
        if eos is not None:
            target_ids = target_ids + [eos]

        input_ids = prompt_ids + target_ids
        attention_mask = [1] * len(input_ids)
        labels = [-100] * len(prompt_ids) + target_ids

        if len(input_ids) == 0:
            return None

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "transition_source": record.get("transition_source", "rollout"),
            "environment_verified": record.get("environment_verified", True),
            "sample_weight": record.get("sample_weight", 1.0),
        }

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return self.examples[index]
