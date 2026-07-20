from __future__ import annotations

import json
import pytest

from training.run_customer_sft import PolicySFTDataset


class FakeTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def encode(self, text, *, add_special_tokens=False, truncation=True, max_length=2048):
        return [hash(text) % 10000 + i for i in range(min(len(text) // 4, max_length))]

    def decode(self, ids, *, skip_special_tokens=False):
        return "decoded"


def _make_success_record():
    return {
        "goal": "Cancel order A1",
        "dialogue_history": [{"role": "user", "content": "Cancel my order"}],
        "agent_visible_business_state": {"identity_verified": True},
        "belief_state_before": {"intent": "cancel_order"},
        "available_tools": {"cancel_order": {}},
        "agent_action": {"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": "Cancelling."},
        "correction_action": None,
        "sample_type": "success",
    }


def _make_correction_record():
    return {
        "goal": "Cancel order A1",
        "dialogue_history": [{"role": "user", "content": "Cancel my order"}],
        "agent_visible_business_state": {"identity_verified": False},
        "belief_state_before": {"intent": "cancel_order"},
        "available_tools": {"cancel_order": {}},
        "agent_action": {"strategy": "cancel", "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1"}}, "response": "Cancelling."},
        "correction_action": {"strategy": "verify_first", "tool_call": {"name": "verify_customer", "arguments": {"customer_id": "C1"}}, "response": "Need to verify first."},
        "sample_type": "correction",
    }


class TestPolicySFTDatasetCorrectionTarget:
    def test_success_uses_agent_action_as_target(self):
        record = _make_success_record()
        ds = PolicySFTDataset([record], FakeTokenizer())
        assert len(ds.examples) == 1
        example = ds.examples[0]
        labels = example["labels"].tolist()
        input_ids = example["input_ids"].tolist()
        target_ids = [l for l in labels if l != -100]
        assert len(target_ids) > 0
        expected_target = json.dumps(record["agent_action"], sort_keys=True, ensure_ascii=False)
        expected_ids = FakeTokenizer().encode(expected_target, add_special_tokens=False, truncation=True, max_length=256)
        expected_ids.append(2)
        assert target_ids == expected_ids

    def test_correction_uses_correction_action_as_target(self):
        record = _make_correction_record()
        ds = PolicySFTDataset([record], FakeTokenizer())
        assert len(ds.examples) == 1
        example = ds.examples[0]
        labels = example["labels"].tolist()
        target_ids = [l for l in labels if l != -100]
        assert len(target_ids) > 0
        expected_target = json.dumps(record["correction_action"], sort_keys=True, ensure_ascii=False)
        expected_ids = FakeTokenizer().encode(expected_target, add_special_tokens=False, truncation=True, max_length=256)
        expected_ids.append(2)
        assert target_ids == expected_ids

    def test_correction_does_not_use_agent_action(self):
        record = _make_correction_record()
        ds = PolicySFTDataset([record], FakeTokenizer())
        example = ds.examples[0]
        labels = example["labels"].tolist()
        target_ids = [l for l in labels if l != -100]
        wrong_target = json.dumps(record["agent_action"], sort_keys=True, ensure_ascii=False)
        wrong_ids = FakeTokenizer().encode(wrong_target, add_special_tokens=False, truncation=True, max_length=256)
        wrong_ids.append(2)
        assert target_ids != wrong_ids

    def test_correction_weight_higher(self):
        success = _make_success_record()
        correction = _make_correction_record()
        ds = PolicySFTDataset([success, correction], FakeTokenizer(), success_sample_weight=1.0, correction_sample_weight=1.5)
        assert len(ds.examples) == 2
        assert ds.examples[0]["sample_weight"].item() == 1.0
        assert ds.examples[1]["sample_weight"].item() == 1.5

    def test_mixed_records(self):
        records = [_make_success_record(), _make_correction_record()]
        ds = PolicySFTDataset(records, FakeTokenizer())
        assert len(ds.examples) == 2

    def test_missing_target_rejected(self):
        record = {
            "goal": "Query order",
            "dialogue_history": [{"role": "user", "content": "Check my order"}],
            "agent_visible_business_state": {},
            "belief_state_before": {},
            "available_tools": {},
            "sample_type": "success",
        }
        ds = PolicySFTDataset([record], FakeTokenizer())
        assert len(ds.examples) == 0

    def test_correction_without_sample_type_uses_agent_action(self):
        record = {
            "goal": "Cancel order",
            "dialogue_history": [{"role": "user", "content": "Cancel my order"}],
            "agent_visible_business_state": {},
            "belief_state_before": {},
            "available_tools": {},
            "agent_action": {"strategy": "cancel", "tool_call": None, "response": "Cancelling."},
            "correction_action": {"strategy": "verify", "tool_call": None, "response": "Verify first."},
        }
        ds = PolicySFTDataset([record], FakeTokenizer())
        assert len(ds.examples) == 1
        example = ds.examples[0]
        labels = example["labels"].tolist()
        target_ids = [l for l in labels if l != -100]
        expected_target = json.dumps(record["agent_action"], sort_keys=True, ensure_ascii=False)
        expected_ids = FakeTokenizer().encode(expected_target, add_special_tokens=False, truncation=True, max_length=256)
        expected_ids.append(2)
        assert target_ids == expected_ids
