from __future__ import annotations

from typing import Any, Optional

from .schemas import BeliefState

INTENT_TO_TOOL = {
    "query_order": "query_order",
    "cancel_order": "cancel_order",
    "return_order": "check_return_eligibility",
}

USER_ACT_KEYWORDS = {
    "provide_order_id": ["order id", "order number", "order_id", "a1", "a10"],
    "provide_customer_id": ["customer id", "customer number", "customer_id", "c0"],
    "provide_email": ["email", "@", "mail"],
    "accept_solution": ["yes", "ok", "okay", "sure", "agree", "confirm", "please", "go ahead", "do it"],
    "reject_solution": ["no", "cancel", "don't", "refuse", "never mind", "stop", "don't want"],
    "ask_refund_timeline": ["refund timeline", "when will refund", "how long refund", "refund take"],
    "ask_next_step": ["what next", "next step", "what should", "what else", "now what"],
    "end_dialogue": ["bye", "goodbye", "thank", "thanks", "that's all", "done"],
}


def classify_user_act(utterance: str) -> str:
    if not utterance:
        return "unknown"
    lower = utterance.lower().strip()
    for act, keywords in USER_ACT_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                return act
    return "unknown"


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
        missing: set[str] = set()
        tool_name = INTENT_TO_TOOL.get(intent)
        if tool_name and tool_name in self._tool_schemas:
            for param in self._tool_schemas[tool_name].get("required", []):
                if param not in known_slots:
                    missing.add(param)
        if intent in self._sop_rules:
            preconditions = self._sop_rules[intent].get("preconditions", {})
            for slot_name, _ in preconditions.items():
                if slot_name not in known_slots and slot_name not in missing:
                    missing.add(slot_name)
        return sorted(missing)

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

        next_user_act = current.next_user_act
        if user_utterance:
            next_user_act = classify_user_act(user_utterance)

        return BeliefState(
            intent=new_intent,
            known_slots=new_known,
            missing_slots=new_missing,
            commitment=new_commitment,
            unresolved_issues=new_unresolved,
            next_user_act=next_user_act,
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
