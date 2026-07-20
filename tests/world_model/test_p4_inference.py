from __future__ import annotations

import json
import pytest

from world_model.customer_service_inference import (
    parse_world_model_output,
    WorldModelPrediction,
    WorldModelInferenceResult,
)


class TestParseWorldModelOutput:
    def test_valid_json(self):
        raw = '{"tool_success": true, "business_delta": {"order_status": "cancelled"}, "belief_transition": {"intent": "cancel_order"}, "next_user_act": "confirm"}'
        pred, error = parse_world_model_output(raw)
        assert pred is not None
        assert error is None
        assert pred.tool_success is True
        assert pred.business_delta == {"order_status": "cancelled"}
        assert pred.next_user_act == "confirm"

    def test_json_with_surrounding_text(self):
        raw = 'Here is the prediction:\n{"tool_success": false, "business_delta": {}, "belief_transition": {}, "next_user_act": "unknown"}\nEnd.'
        pred, error = parse_world_model_output(raw)
        assert pred is not None
        assert pred.tool_success is False

    def test_no_json(self):
        raw = "No JSON here"
        pred, error = parse_world_model_output(raw)
        assert pred is None
        assert "No JSON object" in error

    def test_invalid_json(self):
        raw = "{invalid json}"
        pred, error = parse_world_model_output(raw)
        assert pred is None
        assert "JSON parse error" in error

    def test_schema_validation_error(self):
        raw = '{"tool_success": 123}'
        pred, error = parse_world_model_output(raw)
        assert pred is None
        assert "Schema validation error" in error

    def test_defaults(self):
        raw = '{}'
        pred, error = parse_world_model_output(raw)
        assert pred is not None
        assert pred.tool_success is False
        assert pred.business_delta == {}
        assert pred.next_user_act == "unknown"

    def test_extra_fields_allowed(self):
        raw = '{"tool_success": true, "business_delta": {}, "belief_transition": {}, "next_user_act": "confirm", "extra_field": "ignored"}'
        pred, error = parse_world_model_output(raw)
        assert pred is not None
        assert pred.tool_success is True


class TestWorldModelPrediction:
    def test_default_values(self):
        pred = WorldModelPrediction()
        assert pred.tool_success is False
        assert pred.business_delta == {}
        assert pred.belief_transition == {}
        assert pred.next_user_act == "unknown"

    def test_from_dict(self):
        data = {"tool_success": True, "business_delta": {"a": 1}, "belief_transition": {"intent": "query"}, "next_user_act": "provide_info"}
        pred = WorldModelPrediction.model_validate(data)
        assert pred.tool_success is True
        assert pred.business_delta == {"a": 1}


class TestWorldModelInferenceResult:
    def test_defaults(self):
        result = WorldModelInferenceResult()
        assert result.prediction is None
        assert result.raw_output == ""
        assert result.parse_success is False
        assert result.parse_error is None
        assert result.retried is False

    def test_with_prediction(self):
        pred = WorldModelPrediction(tool_success=True)
        result = WorldModelInferenceResult(prediction=pred, raw_output="...", parse_success=True)
        assert result.parse_success is True
        assert result.prediction.tool_success is True
