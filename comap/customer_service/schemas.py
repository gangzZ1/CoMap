from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator


SCHEMA_VERSION = "1.0"


class ToolCall(BaseModel):
    name: str = Field(..., min_length=1)
    arguments: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_name(self) -> "ToolCall":
        normalized = self.name.strip().lower()
        if normalized != self.name:
            raise ValueError(f"tool name must be lowercase and stripped, got '{self.name}'")
        return self


class AgentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    strategy: str = Field(..., min_length=1)
    tool_call: Optional[ToolCall] = None
    response: str = Field(..., min_length=1)


class BusinessState(BaseModel):
    model_config = ConfigDict(extra="allow")

    customer_id: Optional[str] = None
    identity_verified: bool = False
    order_id: Optional[str] = None
    order_status: Optional[str] = None
    payment_status: Optional[str] = None
    return_eligible: Optional[bool] = None
    return_status: Optional[str] = None
    refund_status: Optional[str] = None


class BeliefState(BaseModel):
    model_config = ConfigDict(extra="allow")

    intent: Optional[str] = None
    known_slots: dict[str, Any] = Field(default_factory=dict)
    missing_slots: list[str] = Field(default_factory=list)
    commitment: str = "unknown"
    unresolved_issues: list[str] = Field(default_factory=list)
    next_user_act: Optional[str] = None


class ToolResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    success: bool
    tool_name: str
    result_data: dict[str, Any] = Field(default_factory=dict)
    error_message: Optional[str] = None


class VerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    passed: bool
    error_codes: list[str] = Field(default_factory=list)
    details: list[str] = Field(default_factory=list)


class OutcomeVerificationResult(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_success: bool
    goal_progress: float = 0.0
    satisfied_conditions: list[str] = Field(default_factory=list)
    remaining_conditions: list[str] = Field(default_factory=list)
    side_effects: list[str] = Field(default_factory=list)


@dataclass
class CustomerServiceStepRecord:
    task_name: str
    task_id: str
    episode_id: str
    round_id: int
    step_id: int
    goal: str
    dialogue_history: list[dict[str, str]]
    agent_action: dict[str, Any]
    tool_result: Optional[dict[str, Any]]
    business_state_before: dict[str, Any]
    business_state_after: dict[str, Any]
    business_state_delta: dict[str, Any]
    belief_state_before: dict[str, Any]
    belief_state_after: dict[str, Any]
    reward: float
    done: bool
    success: bool
    policy_ckpt: str
    schema_version: str = SCHEMA_VERSION
    trajectory_source: str = "mock_retail"
    pred_business_state_after: Optional[dict[str, Any]] = None
    pred_belief_state_after: Optional[dict[str, Any]] = None
    wm_prediction: Optional[dict[str, Any]] = None
    tool_verification: Optional[dict[str, Any]] = None
    sop_verification: Optional[dict[str, Any]] = None
    outcome_verification: Optional[dict[str, Any]] = None
    correction_action: Optional[dict[str, Any]] = None
    correction_verified: Optional[bool] = None
    raw_model_output: Optional[str] = None
    parse_success: bool = True
    parse_error: Optional[str] = None
    agent_visible_business_state: Optional[dict[str, Any]] = None
    transition_source: str = "rollout"
    environment_verified: bool = True
    sample_weight: float = 1.0
    snapshot_id: Optional[str] = None
    state_hash_before: Optional[str] = None
    snapshot_path: Optional[str] = None
    candidate_actions: list[dict[str, Any]] = field(default_factory=list)
    planning_trace: Optional[dict[str, Any]] = None
    selected_candidate_id: Optional[str] = None
    selection_source: Optional[str] = None
    executed_action_hash: Optional[str] = None
    planning_model_calls: int = 0
    replay_count: int = 0
    regeneration_count: int = 0
    tool_success: Optional[bool] = None
    business_risk: float = 0.0
    terminal_success_probability: float = 0.0
    next_user_act: Optional[str] = None
    goal_progress: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ACTION_JSON_SCHEMA = AgentAction.model_json_schema()
BUSINESS_STATE_JSON_SCHEMA = BusinessState.model_json_schema()
BELIEF_STATE_JSON_SCHEMA = BeliefState.model_json_schema()


def parse_agent_action(raw_text: str) -> tuple[AgentAction | None, str | None]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"
    try:
        action = AgentAction.model_validate(data)
        return action, None
    except ValidationError as exc:
        return None, f"Schema validation error: {exc}"


def parse_business_state(raw_text: str) -> tuple[BusinessState | None, str | None]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"
    try:
        state = BusinessState.model_validate(data)
        return state, None
    except ValidationError as exc:
        return None, f"Schema validation error: {exc}"


def parse_belief_state(raw_text: str) -> tuple[BeliefState | None, str | None]:
    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        return None, f"JSON parse error: {exc}"
    try:
        state = BeliefState.model_validate(data)
        return state, None
    except ValidationError as exc:
        return None, f"Schema validation error: {exc}"


def serialize_agent_action(action: AgentAction) -> str:
    return action.model_dump_json(indent=None)


def serialize_business_state(state: BusinessState) -> str:
    return state.model_dump_json(indent=None)


def serialize_belief_state(state: BeliefState) -> str:
    return state.model_dump_json(indent=None)
