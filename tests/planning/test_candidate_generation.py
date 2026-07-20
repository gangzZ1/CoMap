from __future__ import annotations

import json

import pytest

from customer_service.planning.candidate_generator import ActionCandidate, CandidateGenerator


class TestActionCandidate:
    def test_creation(self):
        c = ActionCandidate(
            candidate_id="test1",
            action={"strategy": "ask_for_info", "tool_call": None, "response": "Hello"},
            generation_score=0.9,
            parse_valid=True,
            source="model",
        )
        assert c.candidate_id == "test1"
        assert c.parse_valid is True
        assert c.source == "model"

    def test_to_dict(self):
        c = ActionCandidate(
            candidate_id="test1",
            action={"strategy": "ask_for_info"},
            generation_score=None,
            parse_valid=True,
            source="rule",
        )
        d = c.to_dict()
        assert d["candidate_id"] == "test1"
        assert d["action"] == {"strategy": "ask_for_info"}
        assert d["parse_valid"] is True


class TestCandidateGenerator:
    def test_rule_based_fallback(self):
        gen = CandidateGenerator(num_candidates=2)
        candidates = gen.generate(policy_model=None, tokenizer=None, context="test", num_candidates=2)
        assert len(candidates) >= 1
        assert all(c.source == "rule" for c in candidates)
        assert all(c.parse_valid for c in candidates)

    def test_rule_based_returns_safe_actions(self):
        gen = CandidateGenerator()
        candidates = gen.generate(None, None, "test", num_candidates=2)
        strategies = [c.action.get("strategy") for c in candidates]
        assert "ask_for_info" in strategies
        assert "verify_identity" in strategies

    def test_deduplication(self):
        gen = CandidateGenerator(num_candidates=4)
        c1 = ActionCandidate(candidate_id="a", action={"strategy": "ask_for_info", "tool_call": None, "response": "Hi"}, generation_score=None, parse_valid=True, source="rule")
        c2 = ActionCandidate(candidate_id="b", action={"strategy": "ask_for_info", "tool_call": None, "response": "Hi"}, generation_score=None, parse_valid=True, source="rule")
        result = CandidateGenerator._deduplicate([c1, c2])
        assert len(result) == 1

    def test_dedup_keeps_first(self):
        c1 = ActionCandidate(candidate_id="a", action={"strategy": "x"}, generation_score=None, parse_valid=True, source="model")
        c2 = ActionCandidate(candidate_id="b", action={"strategy": "x"}, generation_score=None, parse_valid=True, source="model")
        result = CandidateGenerator._deduplicate([c1, c2])
        assert result[0].candidate_id == "a"

    def test_different_actions_not_deduped(self):
        c1 = ActionCandidate(candidate_id="a", action={"strategy": "x"}, generation_score=None, parse_valid=True, source="model")
        c2 = ActionCandidate(candidate_id="b", action={"strategy": "y"}, generation_score=None, parse_valid=True, source="model")
        result = CandidateGenerator._deduplicate([c1, c2])
        assert len(result) == 2

    def test_num_candidates_limits_output(self):
        gen = CandidateGenerator(num_candidates=1)
        candidates = gen.generate(None, None, "test", num_candidates=1)
        assert len(candidates) <= 1

    def test_custom_tool_schemas(self):
        gen = CandidateGenerator(tool_schemas={"verify_customer": {"type": "object", "properties": {}}})
        assert gen._tool_schemas == {"verify_customer": {"type": "object", "properties": {}}}
