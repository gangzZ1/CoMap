from __future__ import annotations

from typing import Any, Optional

from ..schemas import BusinessState, OutcomeVerificationResult


class OutcomeVerifier:
    def __init__(self, task_goals: Optional[dict[str, dict[str, Any]]] = None):
        self._task_goals = task_goals or {}

    def register_task_goal(self, task_id: str, goal_conditions: dict[str, Any]) -> None:
        self._task_goals[task_id] = goal_conditions

    def verify(
        self,
        task_id: str,
        final_business_state: BusinessState,
        *,
        goal_override: Optional[dict[str, Any]] = None,
    ) -> OutcomeVerificationResult:
        conditions = goal_override or self._task_goals.get(task_id, {})
        if not conditions:
            return OutcomeVerificationResult(
                task_success=False,
                goal_progress=0.0,
                satisfied_conditions=[],
                remaining_conditions=list(conditions.keys()) if conditions else [],
                side_effects=[],
            )

        satisfied: list[str] = []
        remaining: list[str] = []
        side_effects: list[str] = []

        target_fields = set(conditions.keys())
        state_dict = final_business_state.model_dump()

        for field_name, expected_value in conditions.items():
            actual_value = state_dict.get(field_name)
            if isinstance(expected_value, dict) and "in" in expected_value:
                if actual_value in expected_value["in"]:
                    satisfied.append(field_name)
                else:
                    remaining.append(field_name)
            elif isinstance(expected_value, list):
                if actual_value in expected_value:
                    satisfied.append(field_name)
                else:
                    remaining.append(field_name)
            elif actual_value == expected_value:
                satisfied.append(field_name)
            else:
                remaining.append(field_name)

        for field_name, value in state_dict.items():
            if field_name not in target_fields and value is not None:
                default_value = BusinessState.model_fields[field_name].default
                if value != default_value:
                    side_effects.append(f"{field_name}={value}")

        task_success = len(remaining) == 0
        goal_progress = len(satisfied) / len(conditions) if conditions else 0.0

        return OutcomeVerificationResult(
            task_success=task_success,
            goal_progress=goal_progress,
            satisfied_conditions=satisfied,
            remaining_conditions=remaining,
            side_effects=side_effects,
        )

    def verify_step_progress(
        self,
        state_before: BusinessState,
        state_after: BusinessState,
        task_id: str,
    ) -> OutcomeVerificationResult:
        conditions = self._task_goals.get(task_id, {})
        if not conditions:
            return OutcomeVerificationResult(
                task_success=False,
                goal_progress=0.0,
                satisfied_conditions=[],
                remaining_conditions=[],
                side_effects=[],
            )

        satisfied: list[str] = []
        remaining: list[str] = []

        for field_name, expected_value in conditions.items():
            after_value = getattr(state_after, field_name, None)
            before_value = getattr(state_before, field_name, None)
            if isinstance(expected_value, dict) and "in" in expected_value:
                if after_value in expected_value["in"]:
                    satisfied.append(field_name)
                else:
                    remaining.append(field_name)
            elif isinstance(expected_value, list):
                if after_value in expected_value:
                    satisfied.append(field_name)
                else:
                    remaining.append(field_name)
            elif after_value == expected_value:
                satisfied.append(field_name)
            else:
                remaining.append(field_name)

        task_success = len(remaining) == 0
        goal_progress = len(satisfied) / len(conditions) if conditions else 0.0

        state_after_dict = state_after.model_dump()
        state_before_dict = state_before.model_dump()
        side_effects: list[str] = []
        for field_name, value in state_after_dict.items():
            if field_name not in conditions and value != state_before_dict.get(field_name):
                side_effects.append(f"{field_name}: {state_before_dict.get(field_name)} -> {value}")

        return OutcomeVerificationResult(
            task_success=task_success,
            goal_progress=goal_progress,
            satisfied_conditions=satisfied,
            remaining_conditions=remaining,
            side_effects=side_effects,
        )
