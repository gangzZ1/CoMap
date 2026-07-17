from __future__ import annotations

import json
import pytest

from customer_service.action_parser import ActionParser


SAMPLE_TOOLS = {
    "verify_customer": {
        "properties": {
            "customer_id": {"type": "string"},
        },
        "required": ["customer_id"],
    },
    "query_order": {
        "properties": {
            "order_id": {"type": "string"},
        },
        "required": ["order_id"],
        "business_preconditions": {
            "identity_verified": True,
        },
    },
    "cancel_order": {
        "properties": {
            "order_id": {"type": "string"},
        },
        "required": ["order_id"],
    },
}


class TestActionParser:
    def setup_method(self):
        self.parser = ActionParser(available_tools=SAMPLE_TOOLS)

    def test_valid_action_with_tool(self):
        raw = json.dumps({
            "strategy": "verify customer",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C008"}},
            "response": "Please verify.",
        })
        action, error = self.parser.parse(raw)
        assert error is None
        assert action.tool_call.name == "verify_customer"

    def test_valid_action_no_tool(self):
        raw = json.dumps({
            "strategy": "greet",
            "tool_call": None,
            "response": "How can I help?",
        })
        action, error = self.parser.parse(raw)
        assert error is None
        assert action.tool_call is None

    def test_no_json_found(self):
        action, error = self.parser.parse("no json here")
        assert action is None
        assert "No JSON object" in error

    def test_unknown_tool(self):
        raw = json.dumps({
            "strategy": "test",
            "tool_call": {"name": "nonexistent_tool", "arguments": {}},
            "response": "test",
        })
        action, error = self.parser.parse(raw)
        assert action is None
        assert "Unknown tool" in error

    def test_missing_required_param(self):
        raw = json.dumps({
            "strategy": "query",
            "tool_call": {"name": "query_order", "arguments": {}},
            "response": "test",
        })
        action, error = self.parser.parse(raw)
        assert action is None
        assert "Missing required parameter" in error

    def test_unknown_param(self):
        raw = json.dumps({
            "strategy": "verify",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C008", "extra_param": "val"}},
            "response": "test",
        })
        action, error = self.parser.parse(raw)
        assert action is None
        assert "Unknown parameter" in error

    def test_wrong_param_type(self):
        raw = json.dumps({
            "strategy": "verify",
            "tool_call": {"name": "verify_customer", "arguments": {"customer_id": 123}},
            "response": "test",
        })
        action, error = self.parser.parse(raw)
        assert action is None
        assert "type" in error.lower()

    def test_embedded_json(self):
        raw = 'Some text before {"strategy":"hi","tool_call":null,"response":"hello"} some after'
        action, error = self.parser.parse(raw)
        assert error is None
        assert action.strategy == "hi"

    def test_format_error_action(self):
        error_action = self.parser.format_error_action("bad input")
        assert error_action.strategy == "error_recovery"
        assert error_action.tool_call is None
