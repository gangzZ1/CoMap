from __future__ import annotations

import copy
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn


class EMATeacher:
    """Legacy EMA teacher that deep-copies the full student model.

    DEPRECATED: Use LoRAEMATeacher instead, which only maintains LoRA parameters
    and avoids copying the full backbone. This class is retained for backward
    compatibility but should not be used in new code.
    """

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
            for (tn, tb), (sn, sb) in zip(
                self._teacher.named_buffers(), self._student.named_buffers()
            ):
                if tn != sn:
                    continue
                if tb.is_floating_point():
                    if self._momentum == 0.0:
                        tb.data.copy_(sb.data)
                    else:
                        tb.data.mul_(self._momentum).add_(
                            sb.data, alpha=1.0 - self._momentum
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


class LoRAEMATeacher:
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
        self._device = device

        self._base_model = self._get_base_model(student_model)
        self._ema_state: dict[str, torch.Tensor] = {}
        for name, param in student_model.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                self._ema_state[name] = param.detach().clone()

        if self._device is not None:
            for k in self._ema_state:
                self._ema_state[k] = self._ema_state[k].to(self._device)

    @staticmethod
    def _get_base_model(peft_model: nn.Module) -> nn.Module:
        if hasattr(peft_model, "base_model") and hasattr(peft_model.base_model, "model"):
            return peft_model.base_model.model
        if hasattr(peft_model, "base_model"):
            return peft_model.base_model
        raise ValueError("Student model does not appear to be a PEFT/LoRA model.")

    @property
    def momentum(self) -> float:
        return self._momentum

    @property
    def ema_state(self) -> dict[str, torch.Tensor]:
        return self._ema_state

    @property
    def teacher(self) -> nn.Module:
        return self._student

    def get_teacher_model(self) -> nn.Module:
        return self._student

    @contextmanager
    def use_ema_weights(self):
        self._apply_ema_state()
        try:
            yield
        finally:
            self._apply_student_state()

    def _apply_ema_state(self) -> None:
        self._saved_student_state: dict[str, torch.Tensor] = {}
        for name, param in self._student.named_parameters():
            if name in self._ema_state:
                self._saved_student_state[name] = param.data.clone()
                param.data.copy_(self._ema_state[name])

    def _apply_student_state(self) -> None:
        if not hasattr(self, "_saved_student_state"):
            return
        for name, param in self._student.named_parameters():
            if name in self._saved_student_state:
                param.data.copy_(self._saved_student_state[name])
        self._saved_student_state.clear()

    def update(self) -> None:
        if self._momentum == 1.0:
            return
        with torch.no_grad():
            for name, param in self._student.named_parameters():
                if name not in self._ema_state:
                    continue
                if not param.is_floating_point():
                    continue
                if self._momentum == 0.0:
                    self._ema_state[name].copy_(param.data)
                else:
                    self._ema_state[name].mul_(self._momentum).add_(
                        param.data, alpha=1.0 - self._momentum
                    )

    def state_dict(self) -> dict[str, Any]:
        return {
            "ema_momentum": self._momentum,
            "ema_state": {k: v.clone() for k, v in self._ema_state.items()},
        }

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._momentum = state_dict["ema_momentum"]
        if "ema_state" in state_dict:
            for k, v in state_dict["ema_state"].items():
                self._ema_state[k] = v.clone().to(self._device or "cpu")
        elif "teacher_adapter_state_dict" in state_dict:
            adapter_state = state_dict["teacher_adapter_state_dict"]
            for name, param in self._student.named_parameters():
                if name in adapter_state and name in self._ema_state:
                    self._ema_state[name] = adapter_state[name].clone().to(self._device or "cpu")

    def save(self, path: str | Path) -> None:
        path = Path(path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path)

    def save_adapter(self, output_dir: str | Path) -> None:
        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        self._apply_ema_state()
        self._student.save_pretrained(str(output_dir))
        self._apply_student_state()

    @classmethod
    def from_checkpoint(
        cls,
        student_model: nn.Module,
        checkpoint_path: str | Path,
        device: Optional[torch.device] = None,
    ) -> "LoRAEMATeacher":
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        state_dict = torch.load(checkpoint_path, map_location=device or "cpu")
        momentum = state_dict["ema_momentum"]
        ema = cls(student_model, momentum=momentum, device=device)
        ema.load_state_dict(state_dict)
        return ema
