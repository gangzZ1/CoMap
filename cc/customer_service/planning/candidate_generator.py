from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field, asdict
from typing import Any, Optional

from customer_service.schemas import parse_agent_action
from customer_service.action_parser import ActionParser


@dataclass
class ActionCandidate:
    candidate_id: str
    action: dict[str, Any]
    generation_score: Optional[float]
    parse_valid: bool
    source: str
    is_policy_draft: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CandidateGenerator:
    def __init__(
        self,
        *,
        tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
        num_candidates: int = 4,
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_regeneration_attempts: int = 2,
    ):
        self._tool_schemas = tool_schemas or {}
        self._num_candidates = num_candidates
        self._temperature = temperature
        self._top_p = top_p
        self._max_regeneration_attempts = max_regeneration_attempts
        self._action_parser = ActionParser(available_tools=self._tool_schemas)

    def generate(
        self,
        policy_model,
        tokenizer,
        context,
        num_candidates: Optional[int] = None,
        state: Optional[dict[str, Any]] = None,
    ) -> list[ActionCandidate]:
        k = num_candidates or self._num_candidates
        ctx_str = context if isinstance(context, str) else json.dumps(context, sort_keys=True)
        candidates: list[ActionCandidate] = []

        if policy_model is not None and tokenizer is not None:
            model_candidates = self._generate_from_model(policy_model, tokenizer, ctx_str, k)
            candidates.extend(model_candidates)

        if len(candidates) < k:
            rule_candidates = self._generate_rule_based(k - len(candidates), state=state)
            candidates.extend(rule_candidates)

        candidates = self._filter_unknown_tools(candidates)
        candidates = self._deduplicate(candidates)

        # P0-09: Mark first valid model-generated candidate as policy_draft
        draft_marked = False
        for c in candidates:
            if c.source == "model" and c.parse_valid and not draft_marked:
                c.is_policy_draft = True
                draft_marked = True

        return candidates[:k]

    def _generate_from_model(
        self,
        model,
        tokenizer,
        context: str,
        k: int,
    ) -> list[ActionCandidate]:
        import torch

        valid_candidates = []
        attempt = 0
        max_attempts = 1 + self._max_regeneration_attempts

        while len(valid_candidates) < k and attempt < max_attempts:
            attempt += 1
            batch_candidates = []

            model_inputs = tokenizer(context, return_tensors="pt")
            device = next(model.parameters()).device
            model_inputs = {k_: v.to(device) for k_, v in model_inputs.items()}

            num_return = min(k - len(valid_candidates), 4)
            if num_return <= 0:
                break
            with torch.no_grad():
                outputs = model.generate(
                    **model_inputs,
                    max_new_tokens=256,
                    do_sample=self._temperature > 0,
                    temperature=self._temperature if self._temperature > 0 else None,
                    top_p=self._top_p,
                    num_return_sequences=num_return,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )

            for i in range(outputs.shape[0]):
                generated = outputs[i][model_inputs["input_ids"].shape[-1]:]
                raw_text = tokenizer.decode(generated, skip_special_tokens=True).strip()
                action, parse_error = parse_agent_action(raw_text)
                parse_valid = parse_error is None
                action_dict = action.model_dump() if action else {"strategy": "parse_error", "tool_call": None, "response": raw_text}

                batch_candidates.append(ActionCandidate(
                    candidate_id=str(uuid.uuid4())[:8],
                    action=action_dict,
                    generation_score=None,
                    parse_valid=parse_valid,
                    source="model",
                ))

            for c in batch_candidates:
                if c.parse_valid:
                    valid_candidates.append(c)

        return valid_candidates

    def _generate_rule_based(self, count: int, state: Optional[dict[str, Any]] = None) -> list[ActionCandidate]:
        safe_actions = [
            {"strategy": "ask_for_info", "tool_call": None, "response": "Could you please provide more information about your request?"},
            {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {}}, "response": "For security, I need to verify your identity first."},
        ]
        if state:
            belief = state if isinstance(state, dict) else {}
            customer_id = belief.get("customer_id") or belief.get("belief_state", {}).get("customer_id")
            if customer_id:
                for act in safe_actions:
                    if act.get("tool_call") and act["tool_call"].get("name") == "verify_customer":
                        act["tool_call"]["arguments"]["customer_id"] = customer_id
        candidates = []
        for i in range(min(count, len(safe_actions))):
            candidates.append(ActionCandidate(
                candidate_id=str(uuid.uuid4())[:8],
                action=safe_actions[i],
                generation_score=None,
                parse_valid=True,
                source="rule",
            ))
        return candidates

    def _filter_unknown_tools(self, candidates: list[ActionCandidate]) -> list[ActionCandidate]:
        if not self._tool_schemas:
            return candidates
        filtered = []
        for c in candidates:
            tool_call = c.action.get("tool_call")
            if tool_call and tool_call.get("name"):
                if tool_call["name"] not in self._tool_schemas:
                    filtered.append(ActionCandidate(
                        candidate_id=c.candidate_id,
                        action=c.action,
                        generation_score=c.generation_score,
                        parse_valid=False,
                        source=c.source,
                    ))
                    continue
            filtered.append(c)
        return filtered

    @staticmethod
    def _deduplicate(candidates: list[ActionCandidate]) -> list[ActionCandidate]:
        seen = set()
        unique = []
        for c in candidates:
            tool_call = c.action.get("tool_call")
            strategy = c.action.get("strategy", "")
            if tool_call and tool_call.get("name"):
                key = (tool_call["name"], json.dumps(tool_call.get("arguments", {}), sort_keys=True), strategy)
            else:
                key = json.dumps(c.action, sort_keys=True)
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique
