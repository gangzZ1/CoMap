from __future__ import annotations

import json
import re
from typing import Any, Optional

from .schemas import AgentAction, ToolCall, parse_agent_action


class ActionParser:
    def __init__(self, available_tools: Optional[dict[str, dict[str, Any]]] = None):
        self._available_tools = available_tools or {}

    def register_tool(self, name: str, schema: dict[str, Any]) -> None:
        self._available_tools[name.strip().lower()] = schema

    @property
    def available_tools(self) -> dict[str, dict[str, Any]]:
        return dict(self._available_tools)

    def parse(self, raw_text: str) -> tuple[Optional[AgentAction], Optional[str]]:
        cleaned = raw_text.strip()
        json_match = re.search(r"\{[\s\S]*\}", cleaned)
        if not json_match:
            return None, "No JSON object found in model output."

        action, error = parse_agent_action(json_match.group(0))
        if error is not None:
            return None, error

        if action.tool_call is not None:
            tool_errors = self._validate_tool_call(action.tool_call)
            if tool_errors:
                return None, tool_errors

        return action, None

    def _validate_tool_call(self, tool_call: ToolCall) -> Optional[str]:
        if tool_call.name not in self._available_tools:
            return f"Unknown tool: '{tool_call.name}'. Available: {sorted(self._available_tools.keys())}"

        tool_schema = self._available_tools[tool_call.name]
        required_params = tool_schema.get("required", [])
        properties = tool_schema.get("properties", {})

        for param_name in required_params:
            if param_name not in tool_call.arguments:
                return f"Missing required parameter '{param_name}' for tool '{tool_call.name}'."

        for param_name, param_value in tool_call.arguments.items():
            if param_name not in properties:
                return f"Unknown parameter '{param_name}' for tool '{tool_call.name}'."
            expected_type = properties[param_name].get("type")
            if expected_type and not self._check_type(param_value, expected_type):
                return (
                    f"Parameter '{param_name}' expects type '{expected_type}', "
                    f"got '{type(param_value).__name__}'."
                )

        return None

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

    def format_error_action(self, error_message: str) -> AgentAction:
        return AgentAction(
            strategy="error_recovery",
            tool_call=None,
            response=f"[ACTION_PARSE_ERROR] {error_message}",
        )
