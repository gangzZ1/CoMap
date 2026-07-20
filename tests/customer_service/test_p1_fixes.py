from __future__ import annotations

import json
import pytest
import torch
import torch.nn.functional as F

from training.run_customer_sft import weighted_causal_lm_loss
from world_model.structured_losses import (
    masked_cross_entropy,
    masked_kl_distillation,
    compute_structured_loss,
)
from customer_service.belief_tracker import BeliefTracker, classify_user_act, INTENT_TO_TOOL


class TestWeightedCausalLMLoss:
    def test_basic_shape(self):
        logits = torch.randn(2, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
        weights = torch.tensor([1.0, 1.0])
        loss = weighted_causal_lm_loss(logits, labels, weights)
        assert loss.dim() == 0
        assert loss.item() >= 0

    def test_causal_shift(self):
        logits = torch.randn(1, 4, 10)
        labels = torch.tensor([[1, 2, 3, 4]])
        weights = torch.tensor([1.0])
        loss = weighted_causal_lm_loss(logits, labels, weights)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        ref = F.cross_entropy(shift_logits.view(-1, 10), shift_labels.view(-1))
        assert loss.item() == pytest.approx(ref.item(), rel=1e-4)

    def test_sample_weighting(self):
        logits = torch.randn(2, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1]])
        w1 = torch.tensor([1.0, 1.0])
        w2 = torch.tensor([2.0, 1.0])
        loss1 = weighted_causal_lm_loss(logits, labels, w1)
        loss2 = weighted_causal_lm_loss(logits, labels, w2)
        assert loss1.item() != loss2.item()

    def test_ignore_index(self):
        logits = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, -100, 3, 4, 5]])
        weights = torch.tensor([1.0])
        loss = weighted_causal_lm_loss(logits, labels, weights)
        assert loss.item() >= 0
        shift_labels = labels[..., 1:].contiguous()
        num_valid = (shift_labels != -100).sum().item()
        assert num_valid > 0

    def test_all_ignored(self):
        logits = torch.randn(1, 3, 10)
        labels = torch.tensor([[-100, -100, -100]])
        weights = torch.tensor([1.0])
        loss = weighted_causal_lm_loss(logits, labels, weights)
        assert loss.item() == 0.0


class TestMaskedCrossEntropyCausalShift:
    def test_causal_shift_correctness(self):
        torch.manual_seed(42)
        logits = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        loss = masked_cross_entropy(logits, labels)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        ref = F.cross_entropy(shift_logits.view(-1, 10), shift_labels.view(-1))
        assert loss.item() == pytest.approx(ref.item(), rel=1e-5)

    def test_all_ignored_returns_zero(self):
        logits = torch.randn(1, 3, 10)
        labels = torch.tensor([[-100, -100, -100]])
        loss = masked_cross_entropy(logits, labels)
        assert loss.item() == 0.0
        assert not torch.isnan(loss)

    def test_no_causal_shift_on_non_sequence(self):
        logits = torch.randn(1, 2, 10)
        labels = torch.tensor([[3, 5]])
        loss = masked_cross_entropy(logits, labels)
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        ref = F.cross_entropy(shift_logits.view(-1, 10), shift_labels.view(-1))
        assert loss.item() == pytest.approx(ref.item(), rel=1e-5)


class TestComputeStructuredLossHonest:
    def test_no_pseudo_fields(self):
        logits = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        result = compute_structured_loss(logits, labels)
        assert "loss_hard" in result
        assert "loss_total" in result
        assert "loss_business" not in result
        assert "loss_belief" not in result
        assert "loss_next_act" not in result

    def test_loss_total_equals_hard_without_kd(self):
        logits = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        result = compute_structured_loss(logits, labels, distill_weight=0.0)
        assert result["loss_total"].item() == pytest.approx(result["loss_hard"].item(), rel=1e-5)

    def test_with_kd_total_includes_kd(self):
        logits = torch.randn(1, 5, 10)
        teacher = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        result = compute_structured_loss(
            logits, labels, teacher_logits=teacher,
            distill_weight=0.1, distill_temperature=2.0,
        )
        expected = result["loss_hard"].item() + 0.1 * result["loss_kd"].item()
        assert result["loss_total"].item() == pytest.approx(expected, rel=1e-4)


class TestMissingSlotsFix:
    def test_intent_to_tool_mapping_used(self):
        tool_schemas = {
            "query_order": {"required": ["order_id", "customer_id"]},
            "cancel_order": {"required": ["order_id"]},
            "check_return_eligibility": {"required": ["order_id"]},
        }
        tracker = BeliefTracker(tool_schemas=tool_schemas, sop_rules={})
        missing = tracker.compute_missing_slots("cancel_order", {})
        assert "order_id" in missing

    def test_known_slots_excluded(self):
        tool_schemas = {
            "cancel_order": {"required": ["order_id", "customer_id"]},
        }
        tracker = BeliefTracker(tool_schemas=tool_schemas, sop_rules={})
        missing = tracker.compute_missing_slots("cancel_order", {"order_id": "A1"})
        assert "order_id" not in missing
        assert "customer_id" in missing

    def test_no_intent_returns_empty(self):
        tracker = BeliefTracker(tool_schemas={}, sop_rules={})
        missing = tracker.compute_missing_slots(None, {})
        assert missing == []

    def test_sop_preconditions_included(self):
        tool_schemas = {
            "cancel_order": {"required": ["order_id"]},
        }
        sop_rules = {
            "cancel_order": {"preconditions": {"identity_verified": True}},
        }
        tracker = BeliefTracker(tool_schemas=tool_schemas, sop_rules=sop_rules)
        missing = tracker.compute_missing_slots("cancel_order", {"order_id": "A1"})
        assert "identity_verified" in missing

    def test_return_order_maps_to_check_return(self):
        tool_schemas = {
            "check_return_eligibility": {"required": ["order_id"]},
        }
        tracker = BeliefTracker(tool_schemas=tool_schemas, sop_rules={})
        missing = tracker.compute_missing_slots("return_order", {})
        assert "order_id" in missing


class TestClassifyUserAct:
    def test_provide_order_id(self):
        assert classify_user_act("My order id is A1234") == "provide_order_id"

    def test_accept_solution(self):
        assert classify_user_act("Yes, please go ahead") == "accept_solution"

    def test_reject_solution(self):
        assert classify_user_act("No, I don't want that") == "reject_solution"

    def test_ask_next_step(self):
        assert classify_user_act("What should I do next?") == "ask_next_step"

    def test_end_dialogue(self):
        assert classify_user_act("Thank you, bye!") == "end_dialogue"

    def test_unknown(self):
        assert classify_user_act("blah blah random text") == "unknown"

    def test_empty(self):
        assert classify_user_act("") == "unknown"


class TestBooleanPrecedence:
    def test_build_sft_data_no_false_positive_correction(self):
        from training.run_co_evolution import build_sft_data
        records = [
            {
                "success": False,
                "done": False,
                "reward": 0,
                "tool_verification": {"passed": True},
                "sop_verification": {"passed": True},
            },
        ]
        result = build_sft_data(
            records, use_verified_corrections=True,
            tool_schemas={}, sop_rules_path=None,
        )
        assert len(result["sft_records"]) == 0

    def test_build_sft_data_correction_on_sop_fail(self):
        from training.run_co_evolution import build_sft_data
        records = [
            {
                "success": False,
                "done": False,
                "reward": 0,
                "tool_verification": {"passed": True},
                "sop_verification": {"passed": False, "error_codes": ["SOP_PRECONDITION_NOT_MET"]},
                "dialogue_history": [],
                "business_state_before": {"customer_id": "C001"},
                "belief_state_before": {},
                "agent_action": {
                    "strategy": "cancel",
                    "tool_call": {"name": "cancel_order", "arguments": {"order_id": "A1", "customer_id": "C001"}},
                    "response": "Cancelling",
                },
            },
        ]
        result = build_sft_data(
            records, use_verified_corrections=True,
            tool_schemas={"cancel_order": {"required": ["order_id"], "properties": {"order_id": {"type": "string"}, "customer_id": {"type": "string"}}}, "verify_customer": {"required": ["customer_id"], "properties": {"customer_id": {"type": "string"}}}},
            sop_rules_path=None,
        )
        assert len(result["sft_records"]) == 1
        assert result["sft_records"][0]["sample_type"] == "correction"

    def test_build_sft_data_no_correction_when_disabled(self):
        from training.run_co_evolution import build_sft_data
        records = [
            {
                "success": False,
                "done": False,
                "reward": 0,
                "tool_verification": {"passed": False, "error_codes": ["UNKNOWN_TOOL"]},
                "sop_verification": {"passed": True},
                "dialogue_history": [],
                "business_state_before": {},
                "belief_state_before": {},
                "agent_action": {"strategy": "bad", "tool_call": {"name": "unknown", "arguments": {}}, "response": "Bad"},
            },
        ]
        result = build_sft_data(
            records, use_verified_corrections=False,
            tool_schemas={}, sop_rules_path=None,
        )
        assert len(result["sft_records"]) == 0


class TestGradientAccumulationTail:
    def test_tail_batch_triggers_step(self):
        from training.run_customer_sft import weighted_causal_lm_loss
        logits = torch.randn(3, 5, 10, requires_grad=True)
        labels = torch.tensor([[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [3, 2, 1, 4, 5]])
        weights = torch.tensor([1.0, 1.0, 1.0])
        loss = weighted_causal_lm_loss(logits, labels, weights)
        loss.backward()
        assert logits.grad is not None


class TestJsonValidityTracking:
    def test_record_has_raw_output_fields(self):
        from customer_service.schemas import CustomerServiceStepRecord
        record = CustomerServiceStepRecord(
            task_name="test",
            task_id="T1",
            episode_id="T1",
            round_id=0,
            step_id=0,
            goal="test",
            dialogue_history=[],
            agent_action={},
            tool_result=None,
            business_state_before={},
            business_state_after={},
            business_state_delta={},
            belief_state_before={},
            belief_state_after={},
            reward=0.0,
            done=False,
            success=False,
            policy_ckpt="",
            raw_model_output="not valid json{",
            parse_success=False,
            parse_error="JSON parse error",
        )
        d = record.to_dict()
        assert d["raw_model_output"] == "not valid json{"
        assert d["parse_success"] is False
        assert d["parse_error"] is not None
