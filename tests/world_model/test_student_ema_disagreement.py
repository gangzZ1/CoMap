from __future__ import annotations

from unittest.mock import patch, MagicMock

import pytest

from world_model.disagreement import (
    WorldModelPrediction,
    DisagreementComponents,
    compute_disagreement,
    predict_student_and_ema,
    field_mismatch_rate,
)


class TestComputeDisagreement:
    def test_identical_predictions_zero_disagreement(self):
        pred = WorldModelPrediction(
            tool_success_probability=0.8,
            business_state_delta={"order_status": "cancelled"},
            belief_transition={"intent": "cancel_order"},
            next_user_act="confirm_cancel",
            goal_progress=0.5,
        )
        result = compute_disagreement(pred, pred)
        assert result.total_disagreement == 0.0
        assert result.tool_disagreement == 0.0
        assert result.business_disagreement == 0.0
        assert result.belief_disagreement == 0.0
        assert result.next_act_disagreement == 0.0
        assert result.goal_disagreement == 0.0

    def test_high_tool_disagreement_produces_high_total(self):
        student = WorldModelPrediction(tool_success_probability=1.0)
        ema = WorldModelPrediction(tool_success_probability=0.0)
        result = compute_disagreement(student, ema)
        assert result.tool_disagreement == 1.0
        assert result.total_disagreement > 0.0

    def test_default_weights_sum(self):
        student = WorldModelPrediction(tool_success_probability=0.0, goal_progress=0.0)
        ema = WorldModelPrediction(tool_success_probability=1.0, goal_progress=1.0)
        result = compute_disagreement(student, ema)
        assert result.total_disagreement == pytest.approx(0.2 * 1.0 + 0.2 * 1.0, abs=1e-6)

    def test_custom_weights(self):
        student = WorldModelPrediction(tool_success_probability=0.0)
        ema = WorldModelPrediction(tool_success_probability=1.0)
        result = compute_disagreement(student, ema, weights={"tool": 1.0, "business": 0.0, "belief": 0.0, "next_user_act": 0.0, "goal_progress": 0.0})
        assert result.total_disagreement == pytest.approx(1.0)

    def test_next_act_disagreement_binary(self):
        student = WorldModelPrediction(next_user_act="confirm")
        ema = WorldModelPrediction(next_user_act="deny")
        result = compute_disagreement(student, ema)
        assert result.next_act_disagreement == 1.0

        student2 = WorldModelPrediction(next_user_act="confirm")
        ema2 = WorldModelPrediction(next_user_act="confirm")
        result2 = compute_disagreement(student2, ema2)
        assert result2.next_act_disagreement == 0.0


class TestPredictStudentAndEma:
    @patch("world_model.customer_service_inference.world_model_predict")
    def test_returns_two_predictions(self, mock_predict):
        from world_model.customer_service_inference import WorldModelInferenceResult, WorldModelPrediction as InfPred

        mock_prediction = InfPred(tool_success=True, business_delta={"order_status": "cancelled"}, belief_transition={}, next_user_act="confirm")
        mock_result = WorldModelInferenceResult(prediction=mock_prediction, parse_success=True)
        mock_predict.return_value = mock_result

        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        state = {"goal": "cancel", "dialogue_history": [], "visible_business_state": {}, "belief_state": {}, "available_tools": {}}
        action = {"tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}}

        student_pred, ema_pred = predict_student_and_ema(mock_model, mock_tokenizer, state, action, ema_teacher=mock_model)

        assert isinstance(student_pred, WorldModelPrediction)
        assert isinstance(ema_pred, WorldModelPrediction)

    @patch("world_model.customer_service_inference.world_model_predict")
    def test_no_ema_teacher_returns_default(self, mock_predict):
        from world_model.customer_service_inference import WorldModelInferenceResult, WorldModelPrediction as InfPred

        mock_prediction = InfPred(tool_success=True)
        mock_result = WorldModelInferenceResult(prediction=mock_prediction, parse_success=True)
        mock_predict.return_value = mock_result

        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        state = {"goal": "test"}
        action = {}

        student_pred, ema_pred = predict_student_and_ema(mock_model, mock_tokenizer, state, action)

        assert isinstance(student_pred, WorldModelPrediction)
        assert isinstance(ema_pred, WorldModelPrediction)
        assert ema_pred.tool_success_probability == 0.5

    @patch("world_model.customer_service_inference.world_model_predict")
    def test_none_prediction_returns_default(self, mock_predict):
        from world_model.customer_service_inference import WorldModelInferenceResult

        mock_result = WorldModelInferenceResult(prediction=None, parse_success=False)
        mock_predict.return_value = mock_result

        mock_model = MagicMock()
        mock_tokenizer = MagicMock()
        state = {}
        action = {}

        student_pred, ema_pred = predict_student_and_ema(mock_model, mock_tokenizer, state, action)

        assert student_pred.tool_success_probability == 0.5
        assert student_pred.business_state_delta == {}


class TestFieldMismatchRate:
    def test_identical_dicts(self):
        assert field_mismatch_rate({"a": 1, "b": 2}, {"a": 1, "b": 2}) == 0.0

    def test_all_mismatched(self):
        assert field_mismatch_rate({"a": 1}, {"a": 2}) == 1.0

    def test_empty_dicts(self):
        assert field_mismatch_rate({}, {}) == 0.0

    def test_partial_mismatch(self):
        rate = field_mismatch_rate({"a": 1, "b": 2, "c": 3}, {"a": 1, "b": 99, "c": 3})
        assert rate == pytest.approx(1 / 3)

    def test_different_keys(self):
        rate = field_mismatch_rate({"a": 1}, {"b": 1})
        assert rate == 1.0
