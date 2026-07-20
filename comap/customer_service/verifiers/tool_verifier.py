from __future__ import annotations

import json
from typing import Any, Optional

from ..schemas import AgentAction, BusinessState, ToolCall, VerificationResult


class ToolVerifier:
    def __init__(
        self,
        tool_schemas: dict[str, dict[str, Any]],
        business_state_getter: Optional[callable] = None,
    ):
        self._tool_schemas = {
            name.strip().lower(): schema for name, schema in tool_schemas.items()
        }
        self._business_state_getter = business_state_getter

    @property
    def tool_names(self) -> set[str]:
        return set(self._tool_schemas.keys())

    def verify(
        self,
        action: AgentAction,
        *,
        visible_business_state: Optional[BusinessState] = None,
    ) -> VerificationResult:
        error_codes: list[str] = []
        details: list[str] = []

        if action.tool_call is None:
            return VerificationResult(passed=True, error_codes=[], details=[])

        tool_call = action.tool_call

        if tool_call.name not in self._tool_schemas:
            error_codes.append("UNKNOWN_TOOL")
            details.append(f"Tool '{tool_call.name}' is not registered.")
            return VerificationResult(passed=False, error_codes=error_codes, details=details)

        schema = self._tool_schemas[tool_call.name]
        required = schema.get("required", [])
        properties = schema.get("properties", {})

        for param in required:
            if param not in tool_call.arguments:
                error_codes.append("MISSING_REQUIRED_PARAM")
                details.append(f"Missing required parameter '{param}' for tool '{tool_call.name}'.")

        for param_name, param_value in tool_call.arguments.items():
            if param_name not in properties:
                error_codes.append("UNKNOWN_PARAM")
                details.append(f"Unknown parameter '{param_name}' for tool '{tool_call.name}'.")
                continue
            expected_type = properties[param_name].get("type")
            if expected_type and not self._check_type(param_value, expected_type):
                error_codes.append("PARAM_TYPE_ERROR")
                details.append(
                    f"Parameter '{param_name}' expects '{expected_type}', got '{type(param_value).__name__}'."
                )

        if visible_business_state is not None:
            preconditions = schema.get("business_preconditions", {})
            for field_name, expected_value in preconditions.items():
                if isinstance(visible_business_state, dict):
                    actual_value = visible_business_state.get(field_name)
                else:
                    actual_value = getattr(visible_business_state, field_name, None)
                if isinstance(expected_value, list):
                    if actual_value not in expected_value:
                        error_codes.append("PRECONDITION_VIOLATION")
                        details.append(
                            f"Tool '{tool_call.name}' requires {field_name} in {expected_value}, "
                            f"got '{actual_value}'."
                        )
                elif actual_value != expected_value:
                    error_codes.append("PRECONDITION_VIOLATION")
                    details.append(
                        f"Tool '{tool_call.name}' requires {field_name}={expected_value}, "
                        f"got '{actual_value}'."
                    )

        passed = len(error_codes) == 0
        return VerificationResult(passed=passed, error_codes=error_codes, details=details)

    def verify_tool_execution(
        self,
        tool_call: ToolCall,
        execution_result: dict[str, Any],
    ) -> VerificationResult:
        error_codes: list[str] = []
        details: list[str] = []

        if not execution_result.get("success", False):
            error_codes.append("TOOL_EXECUTION_FAILED")
            error_msg = execution_result.get("error_message", "Unknown error")
            details.append(f"Tool '{tool_call.name}' execution failed: {error_msg}")

        passed = len(error_codes) == 0
        return VerificationResult(passed=passed, error_codes=error_codes, details=details)

    @staticmethod
    def _check_type(value: Any, expected_type: str) -> bool:
        type_map = {
            "string": str,
            "integer": int,
            "number": (int, float),
            "boolean": bool,
            "object": dict,
            "array": list,
        }
        expected = type_map.get(expected_type)
        if expected is None:
            return True
        return isinstance(value, expected)
