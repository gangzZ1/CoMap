from __future__ import annotations

import pytest

from customer_service.planning.candidate_generator import ActionCandidate
from customer_service.planning.action_ranker import rank_candidates, select_best_action, RankedCandidate
from world_model.disagreement import WorldModelPrediction, DisagreementComponents, GateDecision


def _make_candidate(cid, parse_valid=True, action=None):
    if action is None:
        action = {"strategy": "ask_for_info", "tool_call": None, "response": "Hi"}
    return ActionCandidate(candidate_id=cid, action=action, generation_score=None, parse_valid=parse_valid, source="model")


class TestRankCandidates:
    def test_invalid_json_gets_lowest_score(self):
        c = _make_candidate("bad", parse_valid=False)
        ranked = rank_candidates([c])
        assert ranked[0].score == -100.0
        assert ranked[0].gate_decision == "reject_invalid_json"

    def test_scoring_formula(self):
        c = _make_candidate("c1")
        student_pred = {
            "c1": WorldModelPrediction(tool_success_probability=0.9, goal_progress=0.5, business_risk=0.1)
        }
        disagreements = {
            "c1": DisagreementComponents(total_disagreement=0.2)
        }
        sop_risk = {"c1": 0.05}
        ranked = rank_candidates([c], student_predictions=student_pred, disagreements=disagreements, sop_risk_scores=sop_risk)
        expected = 1.0 * 0.9 + 0.8 * 0.5 - 1.2 * 0.1 - 0.8 * 0.2 - 1.5 * 0.05
        assert ranked[0].score == pytest.approx(expected, abs=1e-6)

    def test_accept_sorted_before_replay(self):
        c1 = _make_candidate("c1")
        c2 = _make_candidate("c2")
        gates = {
            "c1": GateDecision(decision="require_replay", disagreement=DisagreementComponents()),
            "c2": GateDecision(decision="accept_prediction", disagreement=DisagreementComponents()),
        }
        ranked = rank_candidates([c1, c2], gate_decisions=gates)
        accept = [r for r in ranked if r.gate_decision == "accept_prediction"]
        replay = [r for r in ranked if r.gate_decision == "require_replay"]
        assert ranked.index(accept[0]) < ranked.index(replay[0])

    def test_replay_sorted_before_reject(self):
        c1 = _make_candidate("c1", parse_valid=False)
        c2 = _make_candidate("c2")
        gates = {
            "c2": GateDecision(decision="require_replay", disagreement=DisagreementComponents()),
        }
        ranked = rank_candidates([c1, c2], gate_decisions=gates)
        replay = [r for r in ranked if r.gate_decision == "require_replay"]
        reject = [r for r in ranked if "reject" in r.gate_decision]
        assert ranked.index(replay[0]) < ranked.index(reject[0])

    def test_no_predictions_defaults(self):
        c = _make_candidate("c1")
        ranked = rank_candidates([c])
        assert ranked[0].score == pytest.approx(1.0 * 0.5 + 0.8 * 0.0 - 1.2 * 0.0 - 0.8 * 0.0 - 1.5 * 0.0)


class TestSelectBestAction:
    def test_returns_safe_clarification_when_all_rejected(self):
        c = _make_candidate("bad", parse_valid=False)
        ranked = rank_candidates([c])
        result = select_best_action(ranked)
        assert result["strategy"] == "safe_clarification"
        assert result["tool_call"] is None

    def test_returns_accept_action_first(self):
        c = _make_candidate("good")
        gates = {"good": GateDecision(decision="accept_prediction", disagreement=DisagreementComponents())}
        ranked = rank_candidates([c], gate_decisions=gates)
        result = select_best_action(ranked)
        assert result["strategy"] == "ask_for_info"

    def test_returns_replay_action_if_no_accept(self):
        c = _make_candidate("replay_c")
        gates = {"replay_c": GateDecision(decision="require_replay", disagreement=DisagreementComponents())}
        ranked = rank_candidates([c], gate_decisions=gates)
        result = select_best_action(ranked)
        assert result["strategy"] == "ask_for_info"

    def test_empty_ranked_returns_safe_clarification(self):
        result = select_best_action([])
        assert result["strategy"] == "safe_clarification"

    def test_invalid_tool_name_rejected(self):
        c = _make_candidate("bad_tool", action={"strategy": "x", "tool_call": {"name": "", "arguments": {}}, "response": "hi"})
        ranked = rank_candidates([c])
        assert ranked[0].gate_decision == "reject_invalid_tool"
        assert ranked[0].score == -100.0
