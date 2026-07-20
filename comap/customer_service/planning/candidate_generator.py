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
        context: str,
        num_candidates: Optional[int] = None,
    ) -> list[ActionCandidate]:
        k = num_candidates or self._num_candidates
        candidates: list[ActionCandidate] = []

        if policy_model is not None and tokenizer is not None:
            model_candidates = self._generate_from_model(policy_model, tokenizer, context, k)
            candidates.extend(model_candidates)

        if len(candidates) < k:
            rule_candidates = self._generate_rule_based(k - len(candidates))
            candidates.extend(rule_candidates)

        candidates = self._deduplicate(candidates)

        return candidates[:k]

    def _generate_from_model(
        self,
        model,
        tokenizer,
        context: str,
        k: int,
    ) -> list[ActionCandidate]:
        import torch

        candidates = []
        model_inputs = tokenizer(context, return_tensors="pt")
        device = next(model.parameters()).device
        model_inputs = {k_: v.to(device) for k_, v in model_inputs.items()}

        num_return = min(k, 4)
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

            candidates.append(ActionCandidate(
                candidate_id=str(uuid.uuid4())[:8],
                action=action_dict,
                generation_score=None,
                parse_valid=parse_valid,
                source="model",
            ))

        return candidates

    def _generate_rule_based(self, count: int) -> list[ActionCandidate]:
        safe_actions = [
            {"strategy": "ask_for_info", "tool_call": None, "response": "Could you please provide more information about your request?"},
            {"strategy": "verify_identity", "tool_call": {"name": "verify_customer", "arguments": {}}, "response": "For security, I need to verify your identity first."},
        ]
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

    @staticmethod
    def _deduplicate(candidates: list[ActionCandidate]) -> list[ActionCandidate]:
        seen = set()
        unique = []
        for c in candidates:
            key = json.dumps(c.action, sort_keys=True)
            if key not in seen:
                seen.add(key)
                unique.append(c)
        return unique
