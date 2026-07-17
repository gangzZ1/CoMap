from __future__ import annotations

from typing import Any, Optional

import yaml

from ..schemas import AgentAction, BusinessState, VerificationResult


class SOPVerifier:
    def __init__(self, rules: Optional[dict[str, Any]] = None, rules_path: Optional[str] = None):
        if rules is not None:
            self._rules = rules
        elif rules_path is not None:
            with open(rules_path, "r", encoding="utf-8") as f:
                self._rules = yaml.safe_load(f)
        else:
            self._rules = {}

    @property
    def rules(self) -> dict[str, Any]:
        return dict(self._rules)

    def verify(
        self,
        action: AgentAction,
        *,
        business_state: BusinessState,
        action_history: Optional[list[dict[str, Any]]] = None,
    ) -> VerificationResult:
        error_codes: list[str] = []
        details: list[str] = []

        if action.tool_call is None:
            return VerificationResult(passed=True, error_codes=[], details=[])

        tool_name = action.tool_call.name
        if tool_name not in self._rules:
            return VerificationResult(passed=True, error_codes=[], details=[])

        rule = self._rules[tool_name]
        preconditions = rule.get("preconditions", {})

        for field_name, expected in preconditions.items():
            actual = getattr(business_state, field_name, None)
            if isinstance(expected, dict) and "in" in expected:
                allowed_values = expected["in"]
                if actual not in allowed_values:
                    error_codes.append("SOP_PRECONDITION_NOT_MET")
                    details.append(
                        f"SOP: {tool_name} requires {field_name} in {allowed_values}, got '{actual}'."
                    )
            elif isinstance(expected, list):
                if actual not in expected:
                    error_codes.append("SOP_PRECONDITION_NOT_MET")
                    details.append(
                        f"SOP: {tool_name} requires {field_name} in {expected}, got '{actual}'."
                    )
            elif isinstance(expected, bool):
                if actual != expected:
                    error_codes.append("SOP_PRECONDITION_NOT_MET")
                    details.append(
                        f"SOP: {tool_name} requires {field_name}={expected}, got '{actual}'."
                    )
            elif actual != expected:
                error_codes.append("SOP_PRECONDITION_NOT_MET")
                details.append(
                    f"SOP: {tool_name} requires {field_name}={expected}, got '{actual}'."
                )

        forbidden_after = rule.get("forbidden_after", [])
        if action_history and forbidden_after:
            previous_tools = [
                h.get("tool_call", {}).get("name")
                for h in action_history
                if h.get("tool_call") is not None
            ]
            for prev_tool in previous_tools:
                if prev_tool in forbidden_after:
                    error_codes.append("SOP_FORBIDDEN_SEQUENCE")
                    details.append(
                        f"SOP: {tool_name} is forbidden after {prev_tool}."
                    )

        required_before = rule.get("required_before", [])
        if required_before:
            previous_tools = {
                h.get("tool_call", {}).get("name")
                for h in (action_history or [])
                if h.get("tool_call") is not None
            }
            for req_tool in required_before:
                if req_tool not in previous_tools:
                    error_codes.append("SOP_MISSING_PREREQUISITE")
                    details.append(
                        f"SOP: {tool_name} requires {req_tool} to be called first."
                    )

        passed = len(error_codes) == 0
        return VerificationResult(passed=passed, error_codes=error_codes, details=details)
