from __future__ import annotations

import copy
import pytest
import torch
import torch.nn as nn

from world_model.ema import EMATeacher


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)

    def forward(self, x):
        return self.linear(x)


class TestEMATeacher:
    def test_initial_params_equal(self):
        student = SimpleModel()
        ema = EMATeacher(student, momentum=0.99)
        for tp, sp in zip(ema.teacher.parameters(), student.parameters()):
            assert torch.equal(tp.data, sp.data)

    def test_one_step_update(self):
        student = SimpleModel()
        ema = EMATeacher(student, momentum=0.99)
        old_params = {n: p.clone() for n, p in student.named_parameters()}

        with torch.no_grad():
            for p in student.parameters():
                p.add_(torch.ones_like(p))

        ema.update()
        for tp, (old_name, old_p) in zip(ema.teacher.parameters(), old_params.items()):
            expected = 0.99 * old_p + 0.01 * (old_p + 1)
            assert torch.allclose(tp.data, expected, atol=1e-6)

    def test_teacher_no_grad(self):
        student = SimpleModel()
        ema = EMATeacher(student, momentum=0.99)
        for p in ema.teacher.parameters():
            assert p.requires_grad is False

    def test_teacher_eval_mode(self):
        student = SimpleModel()
        ema = EMATeacher(student, momentum=0.99)
        assert not ema.teacher.training

    def test_save_and_restore(self, tmp_path):
        student = SimpleModel()
        ema = EMATeacher(student, momentum=0.99)

        with torch.no_grad():
            for p in student.parameters():
                p.add_(torch.ones_like(p))
        ema.update()

        save_path = tmp_path / "ema.pt"
        ema.save(save_path)
        assert save_path.exists()

        ema2 = EMATeacher.from_checkpoint(student, save_path)
        for tp1, tp2 in zip(ema.teacher.parameters(), ema2.teacher.parameters()):
            assert torch.equal(tp1.data, tp2.data)
        assert ema2.momentum == ema.momentum

    def test_momentum_zero(self):
        student = SimpleModel()
        ema = EMATeacher(student, momentum=0.0)

        with torch.no_grad():
            for p in student.parameters():
                p.add_(torch.ones_like(p))
        ema.update()

        for tp, sp in zip(ema.teacher.parameters(), student.parameters()):
            assert torch.equal(tp.data, sp.data)

    def test_momentum_one(self):
        student = SimpleModel()
        ema = EMATeacher(student, momentum=1.0)

        old_params = {n: p.clone() for n, p in student.named_parameters()}
        with torch.no_grad():
            for p in student.parameters():
                p.add_(torch.ones_like(p))
        ema.update()

        for tp, (name, old_p) in zip(ema.teacher.parameters(), old_params.items()):
            assert torch.equal(tp.data, old_p)

    def test_invalid_momentum(self):
        student = SimpleModel()
        with pytest.raises(ValueError):
            EMATeacher(student, momentum=1.5)
        with pytest.raises(ValueError):
            EMATeacher(student, momentum=-0.1)
