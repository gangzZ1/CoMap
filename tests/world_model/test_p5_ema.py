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

    def named_parameters(self):
        return self.base_model.named_parameters()


class FakeAdapter(nn.Module):
    def __init__(self, base_model, lora_a, lora_b):
        super().__init__()
        self.model = base_model
        self.lora_A = lora_a
        self.lora_B = lora_b

    def forward(self, x):
        return self.model(x) + x @ self.lora_A.T @ self.lora_B.T

    def save_pretrained(self, path):
        torch.save({"lora_A": self.lora_A.data, "lora_B": self.lora_B.data}, path)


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

    def test_initial_ema_state_equal(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        for name, tensor in ema.ema_state.items():
            student_param = dict(model.named_parameters())[name]
            assert torch.equal(tensor, student_param.data)

    def test_one_step_update(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        old_ema = {k: v.clone() for k, v in ema.ema_state.items()}

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p))

        ema.update()
        for name, ema_val in ema.ema_state.items():
            old_val = old_ema[name]
            student_val = dict(model.named_parameters())[name].data
            expected = 0.99 * old_val + 0.01 * student_val
            assert torch.allclose(ema_val, expected, atol=1e-6)

    def test_ema_params_no_grad(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)
        for tensor in ema.ema_state.values():
            assert not tensor.requires_grad

    def test_use_ema_weights_context_manager(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p))
        ema.update()

        student_params_before = {name: p.data.clone() for name, p in model.named_parameters() if name in ema.ema_state}

        with ema.use_ema_weights():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    assert not torch.equal(p.data, student_params_before[name])

        for name, p in model.named_parameters():
            if name in ema.ema_state:
                assert torch.equal(p.data, student_params_before[name])

    def test_use_ema_weights_restores_on_exception(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p))
        ema.update()

        student_params_before = {name: p.data.clone() for name, p in model.named_parameters() if name in ema.ema_state}

        with pytest.raises(RuntimeError):
            with ema.use_ema_weights():
                for name, p in model.named_parameters():
                    if name in ema.ema_state:
                        assert not torch.equal(p.data, student_params_before[name])
                raise RuntimeError("test error")

        for name, p in model.named_parameters():
            if name in ema.ema_state:
                assert torch.equal(p.data, student_params_before[name])

    def test_ema_differs_from_student_after_update(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.5)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p))
        ema.update()

        any_different = False
        for name, ema_val in ema.ema_state.items():
            student_val = dict(model.named_parameters())[name].data
            if not torch.equal(ema_val, student_val):
                any_different = True
                break
        assert any_different

    def test_get_teacher_model_different_output_in_context(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p) * 10.0)
        ema.update()

        x = torch.randn(2, 4)
        model.eval()
        with torch.no_grad():
            student_output = model(x).clone()

        with ema.use_ema_weights():
            with torch.no_grad():
                ema_output = model(x).clone()

        assert not torch.allclose(student_output, ema_output, atol=1e-6)

    def test_momentum_zero(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.0)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p))
        ema.update()

        for name, ema_val in ema.ema_state.items():
            student_val = dict(model.named_parameters())[name].data
            assert torch.equal(ema_val, student_val)

    def test_momentum_one(self):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=1.0)

        old_ema = {k: v.clone() for k, v in ema.ema_state.items()}
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p))
        ema.update()

        for name, ema_val in ema.ema_state.items():
            assert torch.equal(ema_val, old_ema[name])

    def test_invalid_momentum(self):
        model = self._make_peft_model()
        with pytest.raises(ValueError):
            LoRAEMATeacher(model, momentum=1.5)

    def test_save_and_restore(self, tmp_path):
        model = self._make_peft_model()
        ema = LoRAEMATeacher(model, momentum=0.99)

        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in ema.ema_state:
                    p.add_(torch.ones_like(p))
        ema.update()

        save_path = tmp_path / "ema_lora.pt"
        ema.save(save_path)
        assert save_path.exists()

        ema2 = LoRAEMATeacher.from_checkpoint(model, save_path)
        for k in ema.ema_state:
            assert torch.equal(ema.ema_state[k], ema2.ema_state[k])
        assert ema2.momentum == ema.momentum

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
