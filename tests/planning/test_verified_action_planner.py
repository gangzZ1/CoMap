from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from customer_service.planning.candidate_generator import ActionCandidate, CandidateGenerator
from customer_service.planning.planner import VerifiedActionPlanner, PlanningResult
from world_model.disagreement import (
    WorldModelPrediction,
    DisagreementComponents,
    GateDecision,
)


def _make_config(use_planning=True, use_gate=True):
    return {
        "planning": {
            "num_candidates": 4,
            "temperature": 0.7,
            "top_p": 0.9,
            "max_regeneration_attempts": 2,
        },
        "uncertainty_gate": {
            "weights": {},
            "low_threshold": 0.15,
            "high_threshold": 0.35,
        },
        "replay": {
            "high_risk_tools": ["cancel_order", "issue_refund"],
        },
        "features": {
            "use_planning": use_planning,
            "use_disagreement_gate": use_gate,
        },
    }


def _make_candidate(cid, parse_valid=True, action=None):
    if action is None:
        action = {"strategy": "ask_for_info", "tool_call": None, "response": "Hi"}
    return ActionCandidate(candidate_id=cid, action=action, generation_score=None, parse_valid=parse_valid, source="rule")


class TestPlanningDisabled:
    def test_returns_single_action_when_both_disabled(self):
        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=False, use_gate=False),
            tool_schemas={},
        )
        result = planner.plan(
            policy_model=None,
            policy_tokenizer=None,
            state={},
        )
        assert result.selection_source == "single_action"
        assert isinstance(result, PlanningResult)

    def test_returns_single_action_no_candidates(self):
        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=False, use_gate=False),
            tool_schemas={},
        )
        result = planner.plan(
            policy_model=None,
            policy_tokenizer=None,
            state={},
        )
        assert result.candidates == []
        assert result.ranked_candidates == []


class TestPlanningEnabled:
    def test_generates_candidates_via_generator(self):
        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=True, use_gate=False),
            tool_schemas={},
        )
        mock_candidates = [
            _make_candidate("c1"),
            _make_candidate("c2"),
        ]
        with patch.object(planner.generator, "generate", return_value=mock_candidates):
            result = planner.plan(
                policy_model=None,
                policy_tokenizer=None,
                state={},
            )
        assert len(result.candidates) == 2

    def test_planning_without_gate_selects_first_valid(self):
        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=True, use_gate=False),
            tool_schemas={},
        )
        mock_candidates = [_make_candidate("c1")]
        with patch.object(planner.generator, "generate", return_value=mock_candidates):
            result = planner.plan(
                policy_model=None,
                policy_tokenizer=None,
                state={},
            )
        assert result.selected_candidate_id == "c1"


class TestDisagreementGating:
    @patch("customer_service.planning.planner.predict_student_and_ema")
    @patch("customer_service.planning.planner.compute_disagreement")
    @patch("customer_service.planning.planner.apply_confidence_gate")
    def test_high_disagreement_triggers_require_replay(self, mock_gate, mock_disagreement, mock_predict):
        high_dis = DisagreementComponents(total_disagreement=0.5)
        mock_disagreement.return_value = high_dis
        mock_gate.return_value = GateDecision(decision="require_replay", disagreement=high_dis)
        mock_predict.return_value = (WorldModelPrediction(), WorldModelPrediction())

        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=True, use_gate=True),
            tool_schemas={},
        )
        mock_snapshot = MagicMock()
        mock_snapshot.state_hash = "abc123"
        mock_snapshot.restore = MagicMock()
        mock_snapshot.task_id = "T001"
        mock_env = MagicMock()
        candidates = [_make_candidate("c1")]
        with patch.object(planner.generator, "generate", return_value=candidates):
            result = planner.plan(
                policy_model=None,
                policy_tokenizer=None,
                student_world_model=MagicMock(),
                ema_teacher=MagicMock(),
                world_model_tokenizer=MagicMock(),
                state={},
                snapshot=mock_snapshot,
                env=mock_env,
            )
        assert result.selection_source == "safe_fallback"

    @patch("customer_service.planning.planner.predict_student_and_ema")
    @patch("customer_service.planning.planner.compute_disagreement")
    @patch("customer_service.planning.planner.apply_confidence_gate")
    def test_low_disagreement_accepts(self, mock_gate, mock_disagreement, mock_predict):
        low_dis = DisagreementComponents(total_disagreement=0.05)
        mock_disagreement.return_value = low_dis
        mock_gate.return_value = GateDecision(decision="accept_prediction", disagreement=low_dis)
        mock_predict.return_value = (WorldModelPrediction(), WorldModelPrediction())

        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=True, use_gate=True),
            tool_schemas={},
        )
        candidates = [_make_candidate("c1")]
        with patch.object(planner.generator, "generate", return_value=candidates):
            result = planner.plan(
                policy_model=None,
                policy_tokenizer=None,
                student_world_model=MagicMock(),
                ema_teacher=MagicMock(),
                world_model_tokenizer=MagicMock(),
                state={},
            )
        assert result.selection_source == "low_disagreement_accept"


class TestSafeFallback:
    def test_all_rejected_falls_back_to_safe_clarification(self):
        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=True, use_gate=True),
            tool_schemas={},
        )
        invalid_candidates = [_make_candidate("bad", parse_valid=False)]
        with patch.object(planner.generator, "generate", return_value=invalid_candidates):
            result = planner.plan(
                policy_model=None,
                policy_tokenizer=None,
                student_world_model=None,
                ema_teacher=None,
                world_model_tokenizer=None,
                state={},
            )
        assert result.selection_source == "safe_fallback"
        assert result.selected_action["strategy"] == "clarify"

    def test_no_candidates_with_gate_returns_safe_fallback(self):
        planner = VerifiedActionPlanner(
            config=_make_config(use_planning=True, use_gate=True),
            tool_schemas={},
        )
        with patch.object(planner.generator, "generate", return_value=[]):
            result = planner.plan(
                policy_model=None,
                policy_tokenizer=None,
                student_world_model=None,
                ema_teacher=None,
                world_model_tokenizer=None,
                state={},
            )
        assert result.selected_action["strategy"] == "clarify"
