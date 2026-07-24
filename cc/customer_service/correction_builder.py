from __future__ import annotations

import json
from typing import Any, Optional

from customer_service.schemas import AgentAction, parse_agent_action
from customer_service.verifiers import ToolVerifier, SOPVerifier, OutcomeVerifier


class CorrectionBuilder:
    def __init__(
        self,
        tool_verifier: ToolVerifier,
        sop_verifier: SOPVerifier,
        outcome_verifier: OutcomeVerifier,
        tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
    ):
        self._tool_verifier = tool_verifier
        self._sop_verifier = sop_verifier
        self._outcome_verifier = outcome_verifier
        self._tool_schemas = tool_schemas or {}

    def build_correction(
        self,
        *,
        dialogue_history: list[dict[str, str]],
        business_state: dict[str, Any],
        belief_state: dict[str, Any],
        failed_action: dict[str, Any],
        tool_verification: Optional[dict[str, Any]] = None,
        sop_verification: Optional[dict[str, Any]] = None,
        wm_prediction: Optional[dict[str, Any]] = None,
        available_tools: Optional[dict[str, dict[str, Any]]] = None,
    ) -> Optional[dict[str, Any]]:
        action, parse_error = parse_agent_action(json.dumps(failed_action))
        if parse_error is not None:
            return self._build_parse_error_correction(failed_action, parse_error)

        error_codes: list[str] = []
        if tool_verification and not tool_verification.get("passed", True):
            error_codes.extend(tool_verification.get("error_codes", []))
        if sop_verification and not sop_verification.get("passed", True):
            error_codes.extend(sop_verification.get("error_codes", []))

        if not error_codes:
            return None

        correction = self._generate_correction_for_errors(
            action=action,
            error_codes=error_codes,
            tool_verification=tool_verification,
            sop_verification=sop_verification,
            business_state=business_state,
            belief_state=belief_state,
            available_tools=available_tools or self._tool_schemas,
        )

        if correction is None:
            return None

        correction_record = {
            "original_action": failed_action,
            "original_error_codes": error_codes,
            "correction_action": correction,
            "wm_prediction": wm_prediction,
            "correction_verified": None,
        }

        return correction_record

    def _build_parse_error_correction(
        self,
        failed_action: dict[str, Any],
        parse_error: str,
    ) -> dict[str, Any]:
        return {
            "original_action": failed_action,
            "original_error_codes": ["ACTION_PARSE_ERROR"],
            "correction_action": {
                "strategy": "recover_from_parse_error",
                "tool_call": None,
                "response": "I apologize, I need to reconsider my approach. Could you please repeat your request?",
            },
            "wm_prediction": None,
            "correction_verified": None,
        }

    def _generate_correction_for_errors(
        self,
        action: AgentAction,
        error_codes: list[str],
        tool_verification: Optional[dict[str, Any]],
        sop_verification: Optional[dict[str, Any]],
        business_state: dict[str, Any],
        belief_state: dict[str, Any],
        available_tools: dict[str, dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        if not action.tool_call:
            return None

        tool_name = action.tool_call.name
        args = action.tool_call.arguments

        if "UNKNOWN_TOOL" in error_codes:
            return {
                "strategy": "use_valid_tool",
                "tool_call": None,
                "response": "I need to use an available tool to help you. Let me check the options.",
            }

        if "MISSING_REQUIRED_PARAM" in error_codes or "MISSING_IDENTITY_VERIFICATION" in error_codes:
            customer_id = business_state.get("customer_id") or args.get("customer_id")
            if customer_id and ("MISSING_IDENTITY_VERIFICATION" in error_codes or "PRECONDITION_VIOLATION" in error_codes):
                return {
                    "strategy": "verify_identity_first",
                    "tool_call": {
                        "name": "verify_customer",
                        "arguments": {"customer_id": customer_id},
                    },
                    "response": "For security purposes, I need to verify your identity first.",
                }
            missing_params = self._get_missing_params(tool_name, args, available_tools)
            if "identity_verified" in str(missing_params):
                if customer_id:
                    return {
                        "strategy": "verify_identity_first",
                        "tool_call": {
                            "name": "verify_customer",
                            "arguments": {"customer_id": customer_id},
                        },
                        "response": "For security purposes, I need to verify your identity first.",
                    }
            return {
                "strategy": "request_missing_info",
                "tool_call": None,
                "response": "I need some additional information to proceed. Could you please provide the required details?",
            }

        if "SOP_PRECONDITION_NOT_MET" in error_codes:
            return self._correct_sop_violation(
                action, sop_verification, business_state, available_tools
            )

        if "SOP_FORBIDDEN_SEQUENCE" in error_codes:
            return {
                "strategy": "find_alternative_approach",
                "tool_call": None,
                "response": "That action isn't available at this point. Let me find another way to help you.",
            }

        return {
            "strategy": "retry_with_correction",
            "tool_call": None,
            "response": "Let me reconsider the best approach for your request.",
        }

    def _correct_sop_violation(
        self,
        action: AgentAction,
        sop_verification: Optional[dict[str, Any]],
        business_state: dict[str, Any],
        available_tools: dict[str, dict[str, Any]],
    ) -> Optional[dict[str, Any]]:
        if not action.tool_call:
            return None

        tool_name = action.tool_call.name
        if tool_name == "cancel_order" and not business_state.get("identity_verified", False):
            customer_id = business_state.get("customer_id") or action.tool_call.arguments.get("customer_id")
            if customer_id:
                return {
                    "strategy": "verify_identity_before_cancel",
                    "tool_call": {
                        "name": "verify_customer",
                        "arguments": {"customer_id": customer_id},
                    },
                    "response": "I need to verify your identity before I can cancel the order.",
                }

        if tool_name == "issue_refund":
            order_id = action.tool_call.arguments.get("order_id")
            return {
                "strategy": "check_return_status_first",
                "tool_call": {
                    "name": "check_return_eligibility",
                    "arguments": {"order_id": order_id},
                },
                "response": "Let me first check the return status for your order.",
            }

        return None

    @staticmethod
    def _get_missing_params(
        tool_name: str,
        provided_args: dict[str, Any],
        tool_schemas: dict[str, dict[str, Any]],
    ) -> list[str]:
        schema = tool_schemas.get(tool_name, {})
        required = schema.get("required", [])
        return [p for p in required if p not in provided_args]
