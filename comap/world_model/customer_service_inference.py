from __future__ import annotations

import json
import re
from typing import Any, Optional

from pydantic import BaseModel, ValidationError


class WorldModelPrediction(BaseModel):
    tool_success: bool = False
    business_delta: dict[str, Any] = {}
    belief_transition: dict[str, Any] = {}
    next_user_act: str = "unknown"
    goal_progress: float = 0.0
    terminal_success_probability: float = 0.0
    business_risk: float = 0.0


class WorldModelInferenceResult(BaseModel):
    prediction: Optional[WorldModelPrediction] = None
    raw_output: str = ""
    parse_success: bool = False
    parse_error: Optional[str] = None
    retried: bool = False


def parse_world_model_output(raw_output: str) -> tuple[Optional[WorldModelPrediction], Optional[str]]:
    cleaned = raw_output.strip()
    json_match = re.search(r"\{[\s\S]*\}", cleaned)
    if not json_match:
        return None, "No JSON object found in model output."
    try:
        data = json.loads(json_match.group(0))
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"
    try:
        pred = WorldModelPrediction.model_validate(data)
        return pred, None
    except ValidationError as exc:
        return None, f"Schema validation error: {exc}"


def world_model_predict(
    model,
    tokenizer,
    *,
    goal: str,
    dialogue_history: list[dict[str, str]],
    visible_business_state: dict[str, Any],
    belief_state: dict[str, Any],
    candidate_action: dict[str, Any],
    available_tools: dict[str, Any],
    max_new_tokens: int = 256,
    temperature: float = 0.0,
    retry_once: bool = True,
) -> WorldModelInferenceResult:
    import torch

    prompt = _build_inference_prompt(
        goal=goal,
        dialogue_history=dialogue_history,
        visible_business_state=visible_business_state,
        belief_state=belief_state,
        candidate_action=candidate_action,
        available_tools=available_tools,
    )

    model_inputs = tokenizer(prompt, return_tensors="pt")
    device = next(model.parameters()).device
    model_inputs = {k: v.to(device) for k, v in model_inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **model_inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=temperature if temperature > 0 else None,
            top_p=0.9 if temperature > 0 else 1.0,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    generated = outputs[0][model_inputs["input_ids"].shape[-1]:]
    raw_text = tokenizer.decode(generated, skip_special_tokens=True).strip()

    prediction, parse_error = parse_world_model_output(raw_text)

    retried = False
    if prediction is None and retry_once:
        with torch.no_grad():
            retry_outputs = model.generate(
                **model_inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        retry_generated = retry_outputs[0][model_inputs["input_ids"].shape[-1]:]
        retry_text = tokenizer.decode(retry_generated, skip_special_tokens=True).strip()
        retry_pred, retry_error = parse_world_model_output(retry_text)
        if retry_pred is not None:
            prediction = retry_pred
            parse_error = None
            retried = True

    return WorldModelInferenceResult(
        prediction=prediction,
        raw_output=raw_text,
        parse_success=prediction is not None,
        parse_error=parse_error,
        retried=retried,
    )


def _build_inference_prompt(
    *,
    goal: str,
    dialogue_history: list[dict[str, str]],
    visible_business_state: dict[str, Any],
    belief_state: dict[str, Any],
    candidate_action: dict[str, Any],
    available_tools: dict[str, Any],
) -> str:
    dialogue_text = "\n".join(
        f"{msg['role'].upper()}: {msg['content']}" for msg in dialogue_history
    )
    output_schema = json.dumps(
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
    return (
        f"You are a dual-space world model for a customer service system. "
        f"Given the current dialogue, visible business state, belief state, and a candidate action, "
        f"predict the outcome.\n\n"
        f"Input:\n"
        f"Task goal: {goal}\n"
        f"Dialogue history: {dialogue_text}\n"
        f"Visible business state: {json.dumps(visible_business_state, sort_keys=True)}\n"
        f"Belief state: {json.dumps(belief_state, sort_keys=True)}\n"
        f"Candidate action: {json.dumps(candidate_action, sort_keys=True)}\n"
        f"Available tools: {json.dumps(sorted(available_tools.keys()))}\n\n"
        f"Instruction: Predict the business state change, belief state change, and next user action "
        f"after the candidate action is executed. Output a single JSON object.\n\n"
        f"Output format:\n{output_schema}\n"
    )
