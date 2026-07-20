from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from world_model.ema import EMATeacher, LoRAEMATeacher


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 2)
        self.bn = nn.BatchNorm1d(2)

    def forward(self, x):
        return self.bn(self.linear(x))


class FakePeftModel(nn.Module):
    def __init__(self, base_model, adapter):
        super().__init__()
        self.base_model = adapter
        self.base_model.model = base_model

    def forward(self, x):
        return self.base_model(x)

    def parameters(self):
        return self.base_model.parameters()


class FakeAdapter(nn.Module):
    def __init__(self, base_model, lora_a, lora_b):
        super().__init__()
        self.model = base_model
        self.lora_a = lora_a
        self.lora_b = lora_b

    def forward(self, x):
        return self.model(x) + x @ self.lora_a.T @ self.lora_b.T

    def save_pretrained(self, path):
        torch.save({"lora_a": self.lora_a.data, "lora_b": self.lora_b.data}, path)


class TestEMATeacherFloatBuffers:
    def test_floating_buffer_updated(self):
        model = SimpleModel()
        model.bn.running_mean.fill_(0.5)
        ema = EMATeacher(model, momentum=0.9)

        with torch.no_grad():
            model.bn.running_mean.fill_(1.0)
        ema.update()

        expected = 0.9 * 0.5 + 0.1 * 1.0
        assert torch.allclose(ema.teacher.bn.running_mean, torch.tensor([expected, expected]), atol=1e-6)

    def test_integer_buffer_not_updated(self):
        model = SimpleModel()
        model.bn.num_batches_tracked.fill_(10)
        ema = EMATeacher(model, momentum=0.9)

        with torch.no_grad():
            model.bn.num_batches_tracked.fill_(20)
        ema.update()

        assert ema.teacher.bn.num_batches_tracked.item() == 10


class TestLoRAEMATeacher:
    def _make_peft_model(self):
        base = SimpleModel()
        lora_a = nn.Parameter(torch.randn(4, 4) * 0.01)
        lora_b = nn.Parameter(torch.randn(2, 4) * 0.01)
        adapter = FakeAdapter(base, lora_a, lora_b)
        return FakePeftModel(base, adapter)

    def test_initial_params_equal(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        for tp, sp in zip(ema.teacher.parameters(), model.parameters()):
            assert torch.equal(tp.data, sp.data)

    def test_one_step_update(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        old_params = {n: p.clone() for n, p in model.named_parameters()}

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.ones_like(p))

        ema.update()
        for tp, (name, old_p) in zip(ema.teacher.parameters(), old_params.items()):
            expected = 0.99 * old_p + 0.01 * (old_p + 1)
            assert torch.allclose(tp.data, expected, atol=1e-6)

    def test_teacher_no_grad(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        for p in ema.teacher.parameters():
            assert p.requires_grad is False

    def test_teacher_eval_mode(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        assert not ema.teacher.training

    def test_momentum_zero(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.0)

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.ones_like(p))
        ema.update()

        for tp, sp in zip(ema.teacher.parameters(), model.parameters()):
            assert torch.equal(tp.data, sp.data)

    def test_momentum_one(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=1.0)

        old_params = {n: p.clone() for n, p in model.named_parameters()}
        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.ones_like(p))
        ema.update()

        for tp, (name, old_p) in zip(ema.teacher.parameters(), old_params.items()):
            assert torch.equal(tp.data, old_p)

    def test_invalid_momentum(self):
        model = self._make_peft_model()
        with pytest.raises(ValueError):
            LoRAEMATeacher(model, momentum=1.5)

    def test_save_and_restore(self, tmp_path):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.ones_like(p))
        ema.update()

        save_path = tmp_path / "ema_lora.pt"
        ema.save(save_path)
        assert save_path.exists()

        ema2 = LoRAEMATeacher.from_checkpoint(model, save_path)
        for tp1, tp2 in zip(ema.teacher.parameters(), ema2.teacher.parameters()):
            assert torch.equal(tp1.data, tp2.data)
        assert ema2.momentum == ema.momentum

    def test_get_teacher_model(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        teacher = ema.get_teacher_model()
        assert teacher is ema.teacher
        assert not teacher.training

    def test_non_peft_model_raises(self):
        model = SimpleModel()
        with pytest.raises(ValueError, match="PEFT"):
            LoRAEMATeacher(model, momentum=0.99)


class TestEMATeacherBufferUpdate:
    def test_only_floating_buffers_emaed(self):
        model = SimpleModel()
        model.bn.running_mean.fill_(0.0)
        model.bn.running_var.fill_(1.0)
        model.bn.num_batches_tracked.fill_(5)

        ema = EMATeacher(model, momentum=0.9)

        with torch.no_grad():
            model.bn.running_mean.fill_(1.0)
            model.bn.running_var.fill_(2.0)
            model.bn.num_batches_tracked.fill_(10)

        ema.update()

        assert torch.allclose(ema.teacher.bn.running_mean, torch.tensor([0.1, 0.1]), atol=1e-6)
        assert torch.allclose(ema.teacher.bn.running_var, torch.tensor([1.1, 1.1]), atol=1e-6)
        assert ema.teacher.bn.num_batches_tracked.item() == 5
