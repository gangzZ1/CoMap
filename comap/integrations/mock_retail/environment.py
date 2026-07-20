from __future__ import annotations

import copy
from typing import Any, Optional

from customer_service.schemas import (
    AgentAction,
    BusinessState,
    ToolResult,
)


RETAIL_TOOLS: dict[str, dict[str, Any]] = {
    "verify_customer": {
        "type": "object",
        "properties": {
            "customer_id": {"type": "string", "description": "Customer identifier"},
        },
        "required": ["customer_id"],
        "business_preconditions": {},
    },
    "query_order": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order identifier"},
        },
        "required": ["order_id"],
        "business_preconditions": {
            "identity_verified": True,
        },
    },
    "cancel_order": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order identifier"},
        },
        "required": ["order_id"],
        "business_preconditions": {
            "identity_verified": True,
        },
    },
    "check_return_eligibility": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order identifier"},
        },
        "required": ["order_id"],
        "business_preconditions": {
            "identity_verified": True,
        },
    },
    "issue_refund": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "description": "Order identifier"},
            "amount": {"type": "number", "description": "Refund amount"},
        },
        "required": ["order_id"],
        "business_preconditions": {
            "identity_verified": True,
        },
    },
}


class MockRetailEnvironment:
    def __init__(
        self,
        *,
        tool_schemas: Optional[dict[str, dict[str, Any]]] = None,
    ):
        self._tool_schemas = tool_schemas or RETAIL_TOOLS
        self._db: dict[str, dict[str, Any]] = {}
        self._current_task_id: Optional[str] = None
        self._current_goal: Optional[str] = None
        self._step_count: int = 0
        self._finished: bool = False
        self._snapshot_stack: list[dict[str, dict[str, Any]]] = []

    @property
    def tool_schemas(self) -> dict[str, dict[str, Any]]:
        return dict(self._tool_schemas)

    @property
    def is_finished(self) -> bool:
        return self._finished

    @property
    def step_count(self) -> int:
        return self._step_count

    def reset(
        self,
        task_id: str,
        goal: str,
        initial_db: dict[str, dict[str, Any]],
    ) -> dict[str, Any]:
        self._current_task_id = task_id
        self._current_goal = goal
        self._db = copy.deepcopy(initial_db)
        self._step_count = 0
        self._finished = False
        self._snapshot_stack = []
        return {
            "task_id": task_id,
            "goal": goal,
            "observation": f"Task: {goal}",
        }

    def step(self, action: AgentAction) -> ToolResult:
        return self.execute_tool(action)

    def get_full_business_state(self, customer_id: Optional[str] = None) -> BusinessState:
        if customer_id and customer_id in self._db:
            record = self._db[customer_id]
            return BusinessState(
                customer_id=customer_id,
                identity_verified=record.get("identity_verified", False),
                order_id=record.get("order_id"),
                order_status=record.get("order_status"),
                payment_status=record.get("payment_status"),
                return_eligible=record.get("return_eligible"),
                return_status=record.get("return_status"),
                refund_status=record.get("refund_status"),
            )
        return BusinessState()

    def get_visible_business_state(self, customer_id: Optional[str] = None) -> dict[str, Any]:
        full_state = self.get_full_business_state(customer_id)
        visible = full_state.model_dump(exclude={"return_eligible"})
        return visible

    def get_business_state(self, customer_id: Optional[str] = None) -> BusinessState:
        return self.get_full_business_state(customer_id)

    def get_agent_visible_state(self, customer_id: Optional[str] = None) -> dict[str, Any]:
        return self.get_visible_business_state(customer_id)

    def get_visible_state(self, customer_id: Optional[str] = None) -> dict[str, Any]:
        return self.get_visible_business_state(customer_id)

    def get_full_state(self, customer_id: Optional[str] = None) -> BusinessState:
        return self.get_full_business_state(customer_id)

    def evaluate_outcome(self, task_id: str, goal_conditions: dict[str, Any], customer_id: str) -> "OutcomeVerificationResult":
        from customer_service.schemas import OutcomeVerificationResult
        from customer_service.verifiers import OutcomeVerifier
        verifier = OutcomeVerifier()
        verifier.register_task_goal(task_id, goal_conditions)
        final_state = self.get_full_business_state(customer_id)
        return verifier.verify(task_id, final_state)

    def execute_tool(self, action: AgentAction) -> ToolResult:
        if action.tool_call is None:
            return ToolResult(
                success=True,
                tool_name="none",
                result_data={},
                error_message=None,
            )

        tool_name = action.tool_call.name
        args = action.tool_call.arguments

        if tool_name not in self._tool_schemas:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                result_data={},
                error_message=f"Unknown tool: {tool_name}",
            )

        handler = getattr(self, f"_exec_{tool_name}", None)
        if handler is None:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                result_data={},
                error_message=f"No handler for tool: {tool_name}",
            )

        try:
            return handler(args)
        except Exception as exc:
            return ToolResult(
                success=False,
                tool_name=tool_name,
                result_data={},
                error_message=str(exc),
            )

    def export_state(self) -> dict[str, Any]:
        return {
            "db": copy.deepcopy(self._db),
            "step_count": self._step_count,
            "finished": self._finished,
            "task_id": self._current_task_id,
            "goal": self._current_goal,
        }

    def import_state(self, state: dict[str, Any]) -> None:
        self._db = copy.deepcopy(state["db"])
        self._step_count = state["step_count"]
        self._finished = state["finished"]
        self._current_task_id = state["task_id"]
        self._current_goal = state["goal"]
        self._snapshot_stack = []

    def save_snapshot(self) -> str:
        snapshot_id = f"snapshot_{len(self._snapshot_stack)}"
        self._snapshot_stack.append(copy.deepcopy(self._db))
        return snapshot_id

    def restore_snapshot(self, snapshot_id: str) -> None:
        try:
            idx = int(snapshot_id.split("_")[1])
        except (ValueError, IndexError):
            raise ValueError(f"Invalid snapshot_id: {snapshot_id}")
        if idx < 0 or idx >= len(self._snapshot_stack):
            raise ValueError(f"Snapshot {snapshot_id} not found.")
        self._db = copy.deepcopy(self._snapshot_stack[idx])

    def _exec_verify_customer(self, args: dict[str, Any]) -> ToolResult:
        customer_id = args.get("customer_id")
        if customer_id not in self._db:
            return ToolResult(
                success=False,
                tool_name="verify_customer",
                result_data={},
                error_message=f"Customer {customer_id} not found.",
            )
        self._db[customer_id]["identity_verified"] = True
        self._step_count += 1
        return ToolResult(
            success=True,
            tool_name="verify_customer",
            result_data={"identity_verified": True},
        )

    def _exec_query_order(self, args: dict[str, Any]) -> ToolResult:
        order_id = args.get("order_id")
        for cid, record in self._db.items():
            if record.get("order_id") == order_id:
                if not record.get("identity_verified", False):
                    return ToolResult(
                        success=False,
                        tool_name="query_order",
                        result_data={},
                        error_message="Identity not verified.",
                    )
                self._step_count += 1
                return ToolResult(
                    success=True,
                    tool_name="query_order",
                    result_data={
                        "order_id": order_id,
                        "order_status": record.get("order_status"),
                        "payment_status": record.get("payment_status"),
                    },
                )
        return ToolResult(
            success=False,
            tool_name="query_order",
            result_data={},
            error_message=f"Order {order_id} not found.",
        )

    def _exec_cancel_order(self, args: dict[str, Any]) -> ToolResult:
        order_id = args.get("order_id")
        for cid, record in self._db.items():
            if record.get("order_id") == order_id:
                if not record.get("identity_verified", False):
                    return ToolResult(
                        success=False,
                        tool_name="cancel_order",
                        result_data={},
                        error_message="Identity not verified.",
                    )
                status = record.get("order_status")
                if status not in ("pending", "processing"):
                    return ToolResult(
                        success=False,
                        tool_name="cancel_order",
                        result_data={},
                        error_message=f"Cannot cancel order in status '{status}'.",
                    )
                self._db[cid]["order_status"] = "cancelled"
                self._step_count += 1
                return ToolResult(
                    success=True,
                    tool_name="cancel_order",
                    result_data={"order_status": "cancelled"},
                )
        return ToolResult(
            success=False,
            tool_name="cancel_order",
            result_data={},
            error_message=f"Order {order_id} not found.",
        )

    def _exec_check_return_eligibility(self, args: dict[str, Any]) -> ToolResult:
        order_id = args.get("order_id")
        for cid, record in self._db.items():
            if record.get("order_id") == order_id:
                if not record.get("identity_verified", False):
                    return ToolResult(
                        success=False,
                        tool_name="check_return_eligibility",
                        result_data={},
                        error_message="Identity not verified.",
                    )
                self._step_count += 1
                return ToolResult(
                    success=True,
                    tool_name="check_return_eligibility",
                    result_data={
                        "return_eligible": record.get("return_eligible", False),
                        "return_status": record.get("return_status", "not_started"),
                    },
                )
        return ToolResult(
            success=False,
            tool_name="check_return_eligibility",
            result_data={},
            error_message=f"Order {order_id} not found.",
        )

    def _exec_issue_refund(self, args: dict[str, Any]) -> ToolResult:
        order_id = args.get("order_id")
        for cid, record in self._db.items():
            if record.get("order_id") == order_id:
                if not record.get("identity_verified", False):
                    return ToolResult(
                        success=False,
                        tool_name="issue_refund",
                        result_data={},
                        error_message="Identity not verified.",
                    )
                return_status = record.get("return_status")
                if return_status not in ("received", "approved"):
                    return ToolResult(
                        success=False,
                        tool_name="issue_refund",
                        result_data={},
                        error_message=f"Cannot issue refund when return_status='{return_status}'.",
                    )
                self._db[cid]["refund_status"] = "issued"
                self._step_count += 1
                return ToolResult(
                    success=True,
                    tool_name="issue_refund",
                    result_data={
                        "refund_status": "issued",
                        "amount": args.get("amount", 0),
                    },
                )
        return ToolResult(
            success=False,
            tool_name="issue_refund",
            result_data={},
            error_message=f"Order {order_id} not found.",
        )
