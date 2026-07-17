from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn


class EMATeacher:
    def __init__(
        self,
        student_model: nn.Module,
        momentum: float = 0.99,
        device: Optional[torch.device] = None,
    ):
        if not 0.0 <= momentum <= 1.0:
            raise ValueError(f"EMA momentum must be in [0, 1], got {momentum}")
        self._momentum = momentum
        self._student = student_model
        self._teacher = copy.deepcopy(student_model)
        self._device = device

        if self._device is not None:
            self._teacher.to(self._device)

        self._teacher.eval()
        for param in self._teacher.parameters():
            param.requires_grad = False

    @property
    def momentum(self) -> float:
        return self._momentum

    @property
    def teacher(self) -> nn.Module:
        return self._teacher

    def update(self) -> None:
        if self._momentum == 1.0:
            return
        with torch.no_grad():
            for teacher_param, student_param in zip(
                self._teacher.parameters(), self._student.parameters()
            ):
                if self._momentum == 0.0:
                    teacher_param.data.copy_(student_param.data)
                else:
                    teacher_param.data.mul_(self._momentum).add_(
                        student_param.data, alpha=1.0 - self._momentum
                    )

    def state_dict(self) -> dict[str, Any]:
        return {
            "ema_momentum": self._momentum,
            "teacher_state_dict": self._teacher.state_dict(),
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._momentum = state_dict["ema_momentum"]
        self._teacher.load_state_dict(state_dict["teacher_state_dict"])
        self._teacher.eval()
        for param in self._teacher.parameters():
            param.requires_grad = False

    def save(self, path: str | Path) -> None:
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    @classmethod
    def from_checkpoint(
        cls,
        student_model: nn.Module,
        checkpoint_path: str | Path,
        device: Optional[torch.device] = None,
    ) -> "EMATeacher":
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        state_dict = torch.load(checkpoint_path, map_location=device or "cpu")
        momentum = state_dict["ema_momentum"]
        ema = cls(student_model, momentum=momentum, device=device)
        ema._teacher.load_state_dict(state_dict["teacher_state_dict"])
        ema._teacher.eval()
        for param in ema._teacher.parameters():
            param.requires_grad = False
        return ema
