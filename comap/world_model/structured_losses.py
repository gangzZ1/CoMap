from __future__ import annotations

import json
from typing import Any

import torch
import torch.nn.functional as F


def masked_cross_entropy(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
) -> torch.Tensor:
    shift_logits = logits[..., :-1, :].contiguous()
    shift_labels = labels[..., 1:].contiguous()
    vocab_size = shift_logits.shape[-1]
    mask = shift_labels.ne(ignore_index)
    if not torch.any(mask):
        return logits.new_zeros(())
    return F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        shift_labels.reshape(-1),
        ignore_index=ignore_index,
    )


def masked_kl_distillation(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    temperature: float = 2.0,
    ignore_index: int = -100,
) -> torch.Tensor:
    shift_student = student_logits[..., :-1, :].contiguous() / temperature
    shift_teacher = teacher_logits[..., :-1, :].contiguous() / temperature
    shift_labels = labels[..., 1:].contiguous()
    mask = shift_labels.ne(ignore_index)
    if not torch.any(mask):
        return student_logits.new_zeros(())

    student_log_probs = F.log_softmax(shift_student, dim=-1)
    teacher_log_probs = F.log_softmax(shift_teacher, dim=-1)
    teacher_probs = F.softmax(shift_teacher, dim=-1)

    kl_per_token = F.kl_div(
        student_log_probs, teacher_probs, reduction="none"
    ).sum(dim=-1)

    kl_loss = (kl_per_token * mask).sum() / mask.sum().clamp(min=1)
    return kl_loss * (temperature ** 2)


def compute_structured_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    teacher_logits: torch.Tensor | None = None,
    distill_weight: float = 0.1,
    distill_temperature: float = 2.0,
    consistency_verification_weight: float = 0.0,  # verification-only; not used in gradient computation when 0.0
    consistency_loss: float | None = None,
    ignore_index: int = -100,
) -> dict[str, torch.Tensor]:
    l_hard = masked_cross_entropy(logits, labels, ignore_index=ignore_index)

    result: dict[str, torch.Tensor] = {
        "loss_hard": l_hard,
    }

    l_total = l_hard

    if teacher_logits is not None and distill_weight > 0:
        l_kd = masked_kl_distillation(
            logits, teacher_logits, labels,
            temperature=distill_temperature,
            ignore_index=ignore_index,
        )
        result["loss_kd"] = l_kd
        l_total = l_total + distill_weight * l_kd
    else:
        result["loss_kd"] = torch.tensor(0.0, device=logits.device)

    if consistency_loss is not None and consistency_verification_weight > 0:
        l_cons = torch.tensor(consistency_loss, device=logits.device, dtype=logits.dtype)
        result["loss_consistency_verification"] = l_cons
        l_total = l_total + consistency_verification_weight * l_cons
    else:
        result["loss_consistency"] = torch.tensor(0.0, device=logits.device)

    result["loss_total"] = l_total
    return result
