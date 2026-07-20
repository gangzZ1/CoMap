from __future__ import annotations

import pytest
import torch

from world_model.structured_losses import (
    masked_cross_entropy,
    masked_kl_distillation,
    compute_structured_loss,
)


class TestMaskedCrossEntropy:
    def test_basic(self):
        logits = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 3, -100, 5, 2]])
        loss = masked_cross_entropy(logits, labels)
        assert loss.item() >= 0

    def test_all_ignored(self):
        logits = torch.randn(1, 3, 10)
        labels = torch.tensor([[-100, -100, -100]])
        loss = masked_cross_entropy(logits, labels)
        assert loss.item() == 0.0


class TestMaskedKLDistillation:
    def test_same_distribution_zero_kl(self):
        logits = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        loss = masked_kl_distillation(logits, logits, labels, temperature=1.0)
        assert loss.item() == pytest.approx(0.0, abs=1e-5)

    def test_all_ignored(self):
        logits = torch.randn(1, 3, 10)
        teacher = torch.randn(1, 3, 10)
        labels = torch.tensor([[-100, -100, -100]])
        loss = masked_kl_distillation(logits, teacher, labels)
        assert loss.item() == 0.0

    def test_temperature_scaling(self):
        logits = torch.randn(1, 3, 10)
        teacher = torch.randn(1, 3, 10)
        labels = torch.tensor([[1, 2, 3]])
        loss_t1 = masked_kl_distillation(logits, teacher, labels, temperature=1.0)
        loss_t2 = masked_kl_distillation(logits, teacher, labels, temperature=2.0)
        assert loss_t2.item() != loss_t1.item()


class TestComputeStructuredLoss:
    def test_without_teacher(self):
        logits = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, -100, 4, 5]])
        result = compute_structured_loss(logits, labels)
        assert "loss_total" in result
        assert "loss_hard" in result
        assert result["loss_kd"].item() == 0.0
        assert "loss_business" not in result
        assert "loss_belief" not in result
        assert "loss_next_act" not in result

    def test_with_teacher(self):
        logits = torch.randn(1, 5, 10)
        teacher = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        result = compute_structured_loss(
            logits, labels, teacher_logits=teacher,
            distill_weight=0.1, distill_temperature=2.0,
        )
        assert result["loss_kd"].item() > 0.0
        assert result["loss_total"].item() > 0.0

    def test_zero_distill_weight(self):
        logits = torch.randn(1, 5, 10)
        teacher = torch.randn(1, 5, 10)
        labels = torch.tensor([[1, 2, 3, 4, 5]])
        result = compute_structured_loss(
            logits, labels, teacher_logits=teacher,
            distill_weight=0.0,
        )
        assert result["loss_kd"].item() == 0.0
