from __future__ import annotations

import pytest
import yaml
from pathlib import Path

from coevolution.config_validation import validate_coevolution_config, validate_coevolution_config_or_raise


CONFIGS_DIR = Path(__file__).parent.parent.parent / "comap" / "configs" / "customer_service"


def _make_valid_config() -> dict:
    return {
        "features": {
            "use_world_model": True,
            "use_ema_distillation": True,
            "use_planning": True,
            "use_disagreement_gate": True,
            "use_counterfactual_replay": True,
            "use_verified_corrections": True,
            "use_multi_round": True,
        },
        "planning": {
            "num_candidates": 4,
            "temperature": 0.7,
            "top_p": 0.9,
            "max_regeneration_attempts": 2,
            "safe_fallback_strategy": "clarify",
        },
        "uncertainty_gate": {
            "weights": {
                "tool": 0.20,
                "business": 0.30,
                "belief": 0.20,
                "next_user_act": 0.10,
                "goal_progress": 0.20,
            },
            "low_threshold": 0.15,
            "high_threshold": 0.35,
        },
        "policy": {
            "model_name_or_path": "/fake/path/policy",
            "learning_rate": 1e-4,
            "epochs": 2,
            "batch_size": 4,
        },
        "world_model": {
            "model_name_or_path": "/fake/path/wm",
            "learning_rate": 2e-5,
            "epochs_per_round": 1,
            "batch_size": 2,
            "ema_momentum": 0.99,
            "distill_weight": 0.1,
            "distill_temperature": 2.0,
            "use_lora": True,
        },
        "replay": {
            "min_reward_gain": 0.01,
            "min_progress_gain": 0.0,
            "require_strict_improvement": True,
            "high_risk_tools": ["cancel_order", "issue_refund"],
        },
    }


class _FakeEnv:
    def export_state(self):
        return {}

    def import_state(self, state):
        pass


class _EnvWithoutExport:
    pass


def test_valid_full_method_config_passes():
    config = _make_valid_config()
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert errors == []


def test_use_ema_without_world_model_fails():
    config = _make_valid_config()
    config["features"]["use_world_model"] = False
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("use_ema_distillation" in e and "use_world_model" in e for e in errors)


def test_use_disagreement_gate_without_ema_fails():
    config = _make_valid_config()
    config["features"]["use_ema_distillation"] = False
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("use_disagreement_gate" in e and "use_ema_distillation" in e for e in errors)


def test_use_disagreement_gate_without_world_model_fails():
    config = _make_valid_config()
    config["features"]["use_world_model"] = False
    config["features"]["use_ema_distillation"] = False
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("use_disagreement_gate" in e and "use_world_model" in e for e in errors)


def test_num_candidates_less_than_2_with_planning_fails():
    config = _make_valid_config()
    config["planning"]["num_candidates"] = 1
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("num_candidates" in e for e in errors)


def test_low_threshold_geq_high_threshold_fails():
    config = _make_valid_config()
    config["uncertainty_gate"]["low_threshold"] = 0.35
    config["uncertainty_gate"]["high_threshold"] = 0.35
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("low_threshold" in e or "high_threshold" in e for e in errors)


def test_low_threshold_greater_than_high_threshold_fails():
    config = _make_valid_config()
    config["uncertainty_gate"]["low_threshold"] = 0.5
    config["uncertainty_gate"]["high_threshold"] = 0.3
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("low_threshold" in e or "high_threshold" in e for e in errors)


def test_counterfactual_replay_env_without_export_import_fails():
    config = _make_valid_config()
    errors = validate_coevolution_config(config, env=_EnvWithoutExport())
    assert any("export_state" in e or "import_state" in e for e in errors)


def test_ema_without_lora_fails():
    config = _make_valid_config()
    config["world_model"]["use_lora"] = False
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("use_lora" in e for e in errors)


def test_ema_without_lora_allowed_with_override():
    config = _make_valid_config()
    config["world_model"]["use_lora"] = False
    config["world_model"]["allow_full_finetune"] = True
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert not any("use_lora" in e for e in errors)


def test_missing_policy_model_path_fails():
    config = _make_valid_config()
    config["policy"]["model_name_or_path"] = None
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert any("model_name_or_path" in e for e in errors)


def test_validate_or_raise_raises():
    config = _make_valid_config()
    config["features"]["use_world_model"] = False
    with pytest.raises(ValueError, match="validation failed"):
        validate_coevolution_config_or_raise(config, env=_FakeEnv())


def test_validate_or_raise_succeeds():
    config = _make_valid_config()
    validate_coevolution_config_or_raise(config, env=_FakeEnv())


def test_ablation_no_planning_config_passes():
    config_path = CONFIGS_DIR / "ablation_no_planning.yaml"
    if not config_path.exists():
        pytest.skip("ablation_no_planning.yaml not found")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config.setdefault("policy", {})["model_name_or_path"] = "/fake/path"
    config.setdefault("world_model", {})["model_name_or_path"] = "/fake/path"
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert errors == []


def test_ablation_no_gate_config_passes():
    config_path = CONFIGS_DIR / "ablation_no_gate.yaml"
    if not config_path.exists():
        pytest.skip("ablation_no_gate.yaml not found")
    with config_path.open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config.setdefault("policy", {})["model_name_or_path"] = "/fake/path"
    config.setdefault("world_model", {})["model_name_or_path"] = "/fake/path"
    errors = validate_coevolution_config(config, env=_FakeEnv())
    assert errors == []
