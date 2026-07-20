from __future__ import annotations

import json
import pytest
import torch
import torch.nn as nn

from training.run_customer_world_model import WorldModelTrainerState
from world_model.ema import EMATeacher


class TestWorldModelTrainerState:
    def test_default_values(self):
        state = WorldModelTrainerState()
        assert state.epoch == 0
        assert state.global_step == 0
        assert state.best_loss == float("inf")

    def test_to_dict_roundtrip(self):
        state = WorldModelTrainerState()
        state.epoch = 3
        state.global_step = 100
        state.best_loss = 0.5
        d = state.to_dict()
        assert d["epoch"] == 3
        assert d["global_step"] == 100
        assert d["best_loss"] == 0.5

        state2 = WorldModelTrainerState.from_dict(d)
        assert state2.epoch == 3
        assert state2.global_step == 100
        assert state2.best_loss == 0.5

    def test_elapsed_seconds(self):
        state = WorldModelTrainerState()
        d = state.to_dict()
        assert "elapsed_seconds" in d
        assert d["elapsed_seconds"] >= 0


class TestCheckpointSaveLoad:
    def test_trainer_state_persistence(self, tmp_path):
        ts = WorldModelTrainerState()
        ts.epoch = 2
        ts.global_step = 50
        ts.best_loss = 0.3

        from common import write_json
        write_json(ts.to_dict(), tmp_path / "trainer_state.json")

        with open(tmp_path / "trainer_state.json") as f:
            loaded_data = json.load(f)

        loaded = WorldModelTrainerState.from_dict(loaded_data)
        assert loaded.epoch == 2
        assert loaded.global_step == 50
        assert loaded.best_loss == 0.3

    def test_ema_save_load(self, tmp_path):
        model = nn.Linear(4, 2)
        ema = EMATeacher(model, momentum=0.99)

        with torch.no_grad():
            for p in model.parameters():
                p.add_(torch.ones_like(p))
        ema.update()

        ema_path = tmp_path / "ema_teacher.pt"
        ema.save(ema_path)
        assert ema_path.exists()

        model2 = nn.Linear(4, 2)
        ema2 = EMATeacher.from_checkpoint(model2, ema_path)
        for tp1, tp2 in zip(ema.teacher.parameters(), ema2.teacher.parameters()):
            assert torch.equal(tp1.data, tp2.data)

    def test_metrics_log_persistence(self, tmp_path):
        from common import write_json, read_json
        metrics_log = [{"epoch": 0, "avg_loss": 1.0}, {"epoch": 1, "avg_loss": 0.5}]
        write_json(metrics_log, tmp_path / "wm_metrics.json")

        loaded = read_json(tmp_path / "wm_metrics.json")
        assert len(loaded) == 2
        assert loaded[0]["avg_loss"] == 1.0
        assert loaded[1]["avg_loss"] == 0.5
