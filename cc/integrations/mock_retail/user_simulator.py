from __future__ import annotations

import copy
import random
from typing import Any, Optional


class MockRetailUserSimulator:
    def __init__(
        self,
        *,
        intent: str = "query_order",
        customer_id: str = "C001",
        order_id: str = "A1024",
        max_turns: int = 10,
        seed: Optional[int] = None,
        personality: str = "neutral",
        disclose_order_id_upfront: bool = True,
    ):
        self._intent = intent
        self._customer_id = customer_id
        self._order_id = order_id
        self._max_turns = max_turns
        self._rng = random.Random(seed)
        self._turn_count = 0
        self._personality = personality
        self._disclose_order_id_upfront = disclose_order_id_upfront
        self._provided_info: dict[str, Any] = {}
        if disclose_order_id_upfront:
            self._provided_info["customer_id"] = customer_id
            self._provided_info["order_id"] = order_id
        self._finished = False
        self._satisfied = False

    @property
    def intent(self) -> str:
        return self._intent

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def is_satisfied(self) -> bool:
        return self._satisfied

    def reset(self) -> str:
        self._turn_count = 0
        self._finished = False
        self._satisfied = False
        return self._generate_initial_utterance()

    def respond(self, agent_response: str, *, tool_result: Optional[dict[str, Any]] = None) -> str:
        self._turn_count += 1

        if self._detect_task_complete(tool_result):
            self._finished = True
            self._satisfied = True
            return self._rng.choice([
                "Thank you, that resolves my issue.",
                "Great, thanks for your help!",
                "Perfect, that's all I needed. Have a good day!",
            ])

        if self._detect_task_failed(tool_result):
            self._finished = True
            self._satisfied = False
            return self._rng.choice([
                "I don't think this is working out. Goodbye.",
                "This isn't helpful. I'll try another way.",
                "Never mind, this is going nowhere.",
            ])

        if self._turn_count >= self._max_turns:
            self._finished = True
            self._satisfied = False
            return self._rng.choice([
                "This is taking too long. I need to go.",
                "I've spent too much time on this already. Goodbye.",
                "I'll deal with this later. Bye.",
            ])

        if self._is_asking_for_info(agent_response):
            return self._provide_requested_info(agent_response)

        return self._generate_generic_response()

    def get_state(self) -> dict[str, Any]:
        return self.export_state()

    def load_state(self, state: dict[str, Any]) -> None:
        self.import_state(state)

    def export_state(self) -> dict[str, Any]:
        return {
            "intent": self._intent,
            "customer_id": self._customer_id,
            "order_id": self._order_id,
            "turn_count": self._turn_count,
            "finished": self._finished,
            "satisfied": self._satisfied,
            "max_turns": self._max_turns,
            "personality": self._personality,
            "disclose_order_id_upfront": self._disclose_order_id_upfront,
            "provided_info": copy.deepcopy(self._provided_info),
            "rng_state": self._rng.getstate(),
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self._turn_count = state.get("turn_count", 0)
        self._finished = state.get("finished", False)
        self._satisfied = state.get("satisfied", False)
        self._max_turns = state.get("max_turns", 10)
        self._personality = state.get("personality", "neutral")
        self._disclose_order_id_upfront = state.get("disclose_order_id_upfront", True)
        if "provided_info" in state:
            self._provided_info = copy.deepcopy(state["provided_info"])
        if "rng_state" in state:
            rng_st = state["rng_state"]
            if isinstance(rng_st, list):
                rng_st = (rng_st[0], tuple(rng_st[1]), rng_st[2])
            self._rng.setstate(rng_st)

    def _generate_initial_utterance(self) -> str:
        if self._disclose_order_id_upfront:
            templates = {
                "query_order": [
                    f"Hi, I'd like to check the status of my order {self._order_id}.",
                    f"Hello, can you tell me what's happening with order {self._order_id}?",
                    f"I want to know where my order {self._order_id} is.",
                ],
                "cancel_order": [
                    f"Hello, I want to cancel my order {self._order_id}.",
                    f"I need to cancel order {self._order_id}, please.",
                    f"Can you help me cancel {self._order_id}?",
                ],
                "return_order": [
                    f"Hi, I need to return my order {self._order_id}. How do I do that?",
                    f"I'd like to return something from order {self._order_id}.",
                    f"My order {self._order_id} isn't what I expected. Can I return it?",
                ],
            }
        else:
            templates = {
                "query_order": [
                    "Hi, I placed an order recently and I'd like to check on it.",
                    "Hello, can you help me find out the status of my purchase?",
                    "I'm calling about an order I made. Can you look it up?",
                ],
                "cancel_order": [
                    "Hello, I need to cancel an order I just placed.",
                    "I want to cancel my recent purchase before it ships.",
                    "Can you help me cancel something I ordered?",
                ],
                "return_order": [
                    "Hi, I received something that doesn't meet my expectations. How do I return it?",
                    "I need to send back an item I bought. What's the process?",
                    "I'm not happy with my purchase. Can you help me return it?",
                ],
            }
        choices = templates.get(self._intent, [f"Hello, I need help with my order."])
        return self._rng.choice(choices)

    def _detect_task_complete(self, tool_result: Optional[dict[str, Any]]) -> bool:
        if tool_result is None or not tool_result.get("success"):
            return False
        tool_name = tool_result.get("tool_name", "")
        result_data = tool_result.get("result_data", {})
        if self._intent == "query_order" and tool_name == "query_order":
            return True
        if self._intent == "cancel_order" and result_data.get("order_status") == "cancelled":
            return True
        if self._intent == "return_order":
            if tool_name == "issue_refund" and result_data.get("refund_status") == "issued":
                return True
            if tool_name == "check_return_eligibility" and result_data.get("return_eligible"):
                return False
        return False

    def _detect_task_failed(self, tool_result: Optional[dict[str, Any]]) -> bool:
        if tool_result is not None and not tool_result.get("success"):
            error_msg = tool_result.get("error_message", "")
            if "not found" in error_msg.lower():
                return True
        return False

    def _is_asking_for_info(self, agent_response: str) -> bool:
        lower = agent_response.lower()
        info_keywords = [
            "customer id", "order id", "email", "verify",
            "confirm", "please provide", "can you give",
            "what is", "what's your",
        ]
        return any(kw in lower for kw in info_keywords)

    def _provide_requested_info(self, agent_response: str) -> str:
        lower = agent_response.lower()
        if "customer id" in lower and "customer_id" in self._provided_info:
            return f"My customer ID is {self._provided_info['customer_id']}."
        if "email" in lower:
            return f"My email is {self._customer_id.lower()}@example.com."
        if "order id" in lower and "order_id" in self._provided_info:
            return f"The order ID is {self._provided_info['order_id']}."
        return "Sure, what do you need to know?"

    def _generate_generic_response(self) -> str:
        responses = [
            "OK, what's the next step?",
            "Alright, please go ahead.",
            "Got it. What else do you need?",
        ]
        return self._rng.choice(responses)
