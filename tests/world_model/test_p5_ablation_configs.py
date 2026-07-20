from __future__ import annotations

import yaml
from pathlib import Path


CONFIGS_DIR = Path(__file__).parent.parent.parent / "comap" / "training" / "configs"
EXPERIMENTS_DIR = CONFIGS_DIR / "experiments"


class TestAblationConfigs:
    def test_ablation_wm_no_ema_has_distill_weight_zero(self):
        with open(EXPERIMENTS_DIR / "ablation_wm_no_ema.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_world_model"] is True
        assert cfg["features"]["use_ema_distillation"] is False
        assert cfg["world_model"]["distill_weight"] == 0.0

    def test_ablation_wm_ema_has_distill_weight_positive(self):
        with open(EXPERIMENTS_DIR / "ablation_wm_ema.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_world_model"] is True
        assert cfg["features"]["use_ema_distillation"] is True
        assert cfg["world_model"]["distill_weight"] > 0

    def test_wm_verify_sft_no_ema(self):
        with open(EXPERIMENTS_DIR / "wm_verify_sft.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_ema_distillation"] is False
        assert cfg["world_model"]["distill_weight"] == 0.0

    def test_wm_ema_verify_sft_has_ema(self):
        with open(EXPERIMENTS_DIR / "wm_ema_verify_sft.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_ema_distillation"] is True

    def test_base_config_no_wm(self):
        with open(EXPERIMENTS_DIR / "base.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_world_model"] is False

    def test_sft_config_no_wm(self):
        with open(EXPERIMENTS_DIR / "sft.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_world_model"] is False

    def test_mock_retail_wm_smoke_no_ema(self):
        with open(CONFIGS_DIR / "mock_retail_wm_smoke.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_world_model"] is True
        assert cfg["features"]["use_ema_distillation"] is False

    def test_mock_retail_wm_ema_smoke_has_ema(self):
        with open(CONFIGS_DIR / "mock_retail_wm_ema_smoke.yaml") as f:
            cfg = yaml.safe_load(f)
        assert cfg["features"]["use_world_model"] is True
        assert cfg["features"]["use_ema_distillation"] is True
        assert cfg["world_model"]["distill_weight"] == 0.1
        assert cfg["world_model"]["ema_momentum"] == 0.99
