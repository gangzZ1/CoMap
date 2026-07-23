from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from .schemas import AgentAction, BusinessState, OutcomeVerificationResult, ToolResult


@runtime_checkable
class CustomerServiceEnvironment(Protocol):
    def reset(self, task_id: str, goal: str, initial_db: dict[str, dict[str, Any]]) -> dict[str, Any]: ...
    def step(self, action: AgentAction) -> ToolResult: ...
    def execute_tool(self, action: AgentAction) -> ToolResult: ...
    def get_visible_state(self, customer_id: str | None = None) -> dict[str, Any]: ...
    def get_full_state(self, customer_id: str | None = None) -> BusinessState: ...
    def export_state(self) -> dict[str, Any]: ...
    def import_state(self, state: dict[str, Any]) -> None: ...
    def evaluate_outcome(self, task_id: str, goal_conditions: dict[str, Any], customer_id: str) -> OutcomeVerificationResult: ...


def build_environment(env_config: dict[str, Any]):
    env_type = env_config.get("type", "mock_retail")
    if env_type == "mock_retail":
        from integrations.mock_retail.environment import MockRetailEnvironment
        return MockRetailEnvironment()
    elif env_type == "tau3_retail":
        from integrations.tau3.tau3_retail_environment import Tau3RetailEnvironment
        return Tau3RetailEnvironment()
    elif env_type == "tau3":
        try:
            from integrations.tau3.environment_adapter import Tau3EnvironmentAdapter
            return Tau3EnvironmentAdapter()
        except ImportError:
            from integrations.tau3.tau3_retail_environment import Tau3RetailEnvironment
            return Tau3RetailEnvironment()
    else:
        raise ValueError(f"Unknown environment type: {env_type}")

