from __future__ import annotations

from typing import Any, Optional

from .schemas import BeliefState


class BeliefTracker:
    def __init__(
        self,
        tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
        sop_rules: Optional[dict[str, Any]] = None,
    ):
        self._tool_schemas = tool_schemas or {}
        self._sop_rules = sop_rules or {}

    def compute_missing_slots(
        self,
        intent: Optional[str],
        known_slots: dict[str, Any],
    ) -> list[str]:
        if not intent:
            return []
        required_for_intent: set[str] = set()
        if intent in self._sop_rules:
            preconditions = self._sop_rules[intent].get("preconditions", {})
            for slot_name, _ in preconditions.items():
                if slot_name not in known_slots:
                    required_for_intent.add(slot_name)
        for tool_name, tool_schema in self._tool_schemas.items():
            for param in tool_schema.get("required", []):
                if param not in known_slots and param not in required_for_intent:
                    pass
        return sorted(required_for_intent)

    def update(
        self,
        current: BeliefState,
        *,
        user_utterance: Optional[str] = None,
        tool_result: Optional[dict[str, Any]] = None,
        intent: Optional[str] = None,
    ) -> BeliefState:
        new_known = dict(current.known_slots)
        new_missing = list(current.missing_slots)
        new_intent = intent or current.intent
        new_commitment = current.commitment
        new_unresolved = list(current.unresolved_issues)

        if tool_result and tool_result.get("success"):
            result_data = tool_result.get("result_data", {})
            for key, value in result_data.items():
                if value is not None:
                    new_known[key] = value

        if user_utterance:
            new_commitment = self._infer_commitment(user_utterance, new_commitment)

        new_missing = self.compute_missing_slots(new_intent, new_known)

        return BeliefState(
            intent=new_intent,
            known_slots=new_known,
            missing_slots=new_missing,
            commitment=new_commitment,
            unresolved_issues=new_unresolved,
            next_user_act=current.next_user_act,
        )

    @staticmethod
    def _infer_commitment(utterance: str, current: str) -> str:
        lower = utterance.lower().strip()
        accept_keywords = ["yes", "ok", "okay", "sure", "agree", "confirm", "please", "go ahead"]
        reject_keywords = ["no", "cancel", "don't", "refuse", "never mind", "stop"]
        for kw in accept_keywords:
            if kw in lower:
                return "accepted"
        for kw in reject_keywords:
            if kw in lower:
                return "rejected"
        return current

    @staticmethod
    def compute_initial_belief(
        goal: str,
        known_slots: Optional[dict[str, Any]] = None,
    ) -> BeliefState:
        intent = None
        goal_lower = goal.lower()
        if "cancel" in goal_lower and "order" in goal_lower:
            intent = "cancel_order"
        elif "return" in goal_lower or "refund" in goal_lower:
            intent = "return_order"
        elif "order" in goal_lower and ("query" in goal_lower or "check" in goal_lower or "status" in goal_lower):
            intent = "query_order"

        return BeliefState(
            intent=intent,
            known_slots=known_slots or {},
            missing_slots=[],
            commitment="unknown",
            unresolved_issues=[],
            next_user_act=None,
        )
