from __future__ import annotations

import pytest

from world_model.disagreement import (
    WorldModelPrediction,
    DisagreementComponents,
    GateDecision,
    apply_confidence_gate,
)


def _make_disagreement(total: float) -> DisagreementComponents:
    return DisagreementComponents(total_disagreement=total)


class TestApplyConfidenceGate:
    def test_low_disagreement_accept(self):
        dis = _make_disagreement(0.05)
        result = apply_confidence_gate(dis)
        assert result.decision == "accept_prediction"

    def test_medium_disagreement_require_replay(self):
        dis = _make_disagreement(0.25)
        result = apply_confidence_gate(dis)
        assert result.decision == "require_replay"

    def test_high_disagreement_reject(self):
        dis = _make_disagreement(0.50)
        result = apply_confidence_gate(dis)
        assert result.decision == "reject_or_regenerate"

    def test_high_risk_tool_always_require_replay(self):
        dis = _make_disagreement(0.01)
        action = {"tool_call": {"name": "cancel_order", "arguments": {}}}
        result = apply_confidence_gate(dis, action=action)
        assert result.decision == "require_replay"

    def test_high_risk_issue_refund(self):
        dis = _make_disagreement(0.02)
        action = {"tool_call": {"name": "issue_refund", "arguments": {}}}
        result = apply_confidence_gate(dis, action=action)
        assert result.decision == "require_replay"

    def test_low_threshold_boundary(self):
        dis = _make_disagreement(0.15)
        result = apply_confidence_gate(dis, low_threshold=0.15)
        assert result.decision == "accept_prediction"

    def test_just_above_low_threshold(self):
        dis = _make_disagreement(0.151)
        result = apply_confidence_gate(dis, low_threshold=0.15)
        assert result.decision == "require_replay"

    def test_high_threshold_boundary(self):
        dis = _make_disagreement(0.35)
        result = apply_confidence_gate(dis, high_threshold=0.35)
        assert result.decision == "require_replay"

    def test_just_above_high_threshold(self):
        dis = _make_disagreement(0.351)
        result = apply_confidence_gate(dis, high_threshold=0.35)
        assert result.decision == "reject_or_regenerate"

    def test_returns_gate_decision(self):
        dis = _make_disagreement(0.05)
        student = WorldModelPrediction(tool_success_probability=0.9)
        ema = WorldModelPrediction(tool_success_probability=0.8)
        result = apply_confidence_gate(dis, student_prediction=student, ema_prediction=ema)
        assert isinstance(result, GateDecision)
        assert result.student_prediction is not None
        assert result.ema_prediction is not None

    def test_custom_high_risk_tools(self):
        dis = _make_disagreement(0.01)
        action = {"tool_call": {"name": "custom_dangerous_tool", "arguments": {}}}
        result = apply_confidence_gate(dis, action=action, high_risk_tools=["custom_dangerous_tool"])
        assert result.decision == "require_replay"

    def test_no_action_no_high_risk(self):
        dis = _make_disagreement(0.01)
        result = apply_confidence_gate(dis, action=None)
        assert result.decision == "accept_prediction"

    def test_action_without_tool_call(self):
        dis = _make_disagreement(0.01)
        action = {"strategy": "ask_for_info"}
        result = apply_confidence_gate(dis, action=action)
        assert result.decision == "accept_prediction"
