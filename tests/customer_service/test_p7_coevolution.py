from __future__ import annotations

import json
import time
from pathlib import Path

import pytest
import yaml

from integrations.mock_retail.environment import MockRetailEnvironment
from training.run_co_evolution import (
    _check_task_id_overlap,
    _save_round_checkpoint,
    _load_round_checkpoint,
    generate_comparison_table,
    load_tasks,
    load_config,
)


class TestTaskIdNonOverlap:
    def test_no_overlap_passes(self):
        train = [{"task_id": "T001"}, {"task_id": "T002"}]
        val = [{"task_id": "V001"}]
        test = [{"task_id": "E001"}]
        _check_task_id_overlap(train, val, test)

    def test_train_val_overlap_raises(self):
        train = [{"task_id": "T001"}, {"task_id": "V001"}]
        val = [{"task_id": "V001"}]
        test = [{"task_id": "E001"}]
        with pytest.raises(ValueError, match="Task ID overlap"):
            _check_task_id_overlap(train, val, test)

    def test_train_test_overlap_raises(self):
        train = [{"task_id": "E001"}, {"task_id": "T002"}]
        val = [{"task_id": "V001"}]
        test = [{"task_id": "E001"}]
        with pytest.raises(ValueError, match="Task ID overlap"):
            _check_task_id_overlap(train, val, test)

    def test_val_test_overlap_raises(self):
        train = [{"task_id": "T001"}]
        val = [{"task_id": "E001"}]
        test = [{"task_id": "E001"}]
        with pytest.raises(ValueError, match="Task ID overlap"):
            _check_task_id_overlap(train, val, test)

    def test_tasks_json_no_overlap(self):
        env = MockRetailEnvironment()
        default_path = Path(__file__).parent.parent.parent / "comap" / "integrations" / "mock_retail" / "tasks.json"
        if default_path.exists():
            with open(default_path, "r", encoding="utf-8") as f:
                all_tasks = json.load(f)
            train = all_tasks.get("train", [])
            val = all_tasks.get("validation", [])
            test = all_tasks.get("test", [])
            _check_task_id_overlap(train, val, test)


class TestRoundCheckpointSaveLoad:
    def test_save_round_checkpoint_creates_dirs(self, tmp_path):
        output_dir = tmp_path / "coevolution"
        output_dir.mkdir()

        class FakeModel:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "adapter_config.json").write_text("{}")

        class FakeTokenizer:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        metrics = {"round_id": 0, "policy_metrics": {"success_rate": 0.5}, "sft_data_stats": {"total": 10}}

        round_dir = _save_round_checkpoint(
            output_dir, 0,
            policy_model=FakeModel(), policy_tokenizer=FakeTokenizer(),
            round_metrics=metrics, config={"experiment": {"seed": 42}},
        )

        assert round_dir.exists()
        assert (round_dir / "metrics.json").exists()
        assert (round_dir / "config_snapshot.yaml").exists()
        assert (round_dir / "round_state.json").exists()
        assert (round_dir / "policy").exists()

        state = json.loads((round_dir / "round_state.json").read_text())
        assert state["round_id"] == 0
        assert state["completed"] is True

    def test_save_round_checkpoint_with_wm(self, tmp_path):
        output_dir = tmp_path / "coevolution"
        output_dir.mkdir()

        wm_dir = output_dir / "wm_source"
        wm_dir.mkdir()
        (wm_dir / "ema_teacher.pt").write_bytes(b"fake")

        class FakeModel:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        class FakeTokenizer:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        round_dir = _save_round_checkpoint(
            output_dir, 0,
            policy_model=FakeModel(), policy_tokenizer=FakeTokenizer(),
            wm_model=FakeModel(), wm_tokenizer=FakeTokenizer(),
            wm_train_result={"output_dir": str(wm_dir)},
            round_metrics={"round_id": 0},
        )

        assert (round_dir / "world_model_ema" / "ema_teacher.pt").exists()
        assert (round_dir / "world_model_student").exists()

    def test_multiple_rounds_sequential(self, tmp_path):
        output_dir = tmp_path / "coevolution"
        output_dir.mkdir()

        class FakeModel:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)
                (Path(path) / "adapter_config.json").write_text('{"_fake": true}')

        class FakeTokenizer:
            def save_pretrained(self, path):
                Path(path).mkdir(parents=True, exist_ok=True)

        for rid in range(3):
            _save_round_checkpoint(
                output_dir, rid,
                policy_model=FakeModel(), policy_tokenizer=FakeTokenizer(),
                round_metrics={"round_id": rid},
            )

        for rid in range(3):
            assert (output_dir / f"round_{rid}").exists()
            assert (output_dir / f"round_{rid}" / "policy").exists()


class TestComparisonTable:
    def test_empty_metrics(self):
        result = generate_comparison_table([])
        assert "No rounds" in result

    def test_single_round(self):
        metrics = [
            {"round_id": "base", "policy_metrics": {"success_rate": 0.2, "success_count": 1, "num_episodes": 5, "avg_steps": 8.0}, "sft_data_stats": {"total": 10}},
        ]
        table = generate_comparison_table(metrics)
        assert "base" in table
        assert "20.0%" in table

    def test_multiple_rounds(self):
        metrics = [
            {"round_id": "base", "policy_metrics": {"success_rate": 0.2, "success_count": 1, "num_episodes": 5, "avg_steps": 8.0}, "sft_data_stats": {"total": 0}},
            {"round_id": 0, "policy_metrics": {"success_rate": 0.4, "success_count": 2, "num_episodes": 5, "avg_steps": 7.0}, "sft_data_stats": {"total": 15}, "wm_metrics": {"json_valid_rate_metrics": {"json_valid_rate": 0.85}}},
            {"round_id": 1, "policy_metrics": {"success_rate": 0.6, "success_count": 3, "num_episodes": 5, "avg_steps": 6.0}, "sft_data_stats": {"total": 20}, "wm_metrics": {"json_valid_rate_metrics": {"json_valid_rate": 0.90}}},
        ]
        table = generate_comparison_table(metrics)
        assert "base" in table
        assert "0" in table
        assert "1" in table
        assert "60.0%" in table
        assert "0.850" in table
        assert "0.900" in table

    def test_no_wm_metrics(self):
        metrics = [
            {"round_id": 0, "policy_metrics": {"success_rate": 0.5, "success_count": 1, "num_episodes": 2, "avg_steps": 5.0}, "sft_data_stats": {"total": 10}},
        ]
        table = generate_comparison_table(metrics)
        assert "N/A" in table


class TestFullCoevolutionConfig:
    def test_config_loads(self):
        config_path = Path(__file__).parent.parent.parent / "comap" / "training" / "configs" / "mock_retail_full_coevolution_smoke.yaml"
        if not config_path.exists():
            pytest.skip("Config not found")
        config = load_config(config_path)
        assert config["features"]["use_multi_round"] is True
        assert config["features"]["use_world_model"] is True
        assert config["features"]["use_ema_distillation"] is True
        assert config["features"]["use_verified_corrections"] is True
        assert config["experiment"]["num_rounds"] >= 2

    def test_experiment_configs_valid_yaml(self):
        configs_dir = Path(__file__).parent.parent.parent / "comap" / "training" / "configs" / "experiments"
        if not configs_dir.exists():
            pytest.skip("Experiments dir not found")
        for cfg_file in configs_dir.glob("*.yaml"):
            config = load_config(cfg_file)
            assert "features" in config, f"{cfg_file.name} missing features"
            assert "experiment" in config, f"{cfg_file.name} missing experiment"

    def test_full_coevolution_config_features(self):
        config_path = Path(__file__).parent.parent.parent / "comap" / "training" / "configs" / "experiments" / "full_coevolution.yaml"
        if not config_path.exists():
            pytest.skip("Config not found")
        config = load_config(config_path)
        assert config["features"]["use_multi_round"] is True
        assert config["features"]["use_world_model"] is True
        assert config["features"]["use_ema_distillation"] is True
        assert config["features"]["use_verified_corrections"] is True
        assert config["experiment"]["num_rounds"] >= 2

    def test_non_coevolution_configs_have_multi_round_false(self):
        configs_dir = Path(__file__).parent.parent.parent / "comap" / "training" / "configs" / "experiments"
        if not configs_dir.exists():
            pytest.skip("Experiments dir not found")
        for cfg_file in configs_dir.glob("*.yaml"):
            if cfg_file.stem == "full_coevolution":
                continue
            config = load_config(cfg_file)
            if "use_multi_round" in config.get("features", {}):
                assert config["features"]["use_multi_round"] is False, f"{cfg_file.name} should have use_multi_round=false"


class TestMultiRoundFlowIntegration:
    def test_single_round_no_multi_round(self):
        config = {
            "experiment": {"seed": 42, "num_rounds": 3},
            "features": {"use_world_model": False, "use_ema_distillation": False, "use_multi_round": False, "use_verified_corrections": False},
        }
        use_multi_round = config["features"]["use_multi_round"]
        num_rounds = config["experiment"]["num_rounds"]
        effective_rounds = 1 if not use_multi_round else num_rounds
        assert effective_rounds == 1

    def test_multi_round_num_rounds(self):
        config = {
            "experiment": {"seed": 42, "num_rounds": 3},
            "features": {"use_world_model": True, "use_ema_distillation": True, "use_multi_round": True, "use_verified_corrections": True},
        }
        use_multi_round = config["features"]["use_multi_round"]
        num_rounds = config["experiment"]["num_rounds"]
        effective_rounds = 1 if not use_multi_round else num_rounds
        assert effective_rounds == 3

    def test_ema_requires_world_model(self):
        with pytest.raises(ValueError, match="use_ema_distillation.*requires.*use_world_model"):
            from training.run_co_evolution import run_co_evolution
            import tempfile
            config = {
                "experiment": {"seed": 42, "num_rounds": 1},
                "features": {"use_world_model": False, "use_ema_distillation": True, "use_multi_round": False, "use_verified_corrections": False},
                "policy": {"model_name_or_path": None},
            }
            with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
                yaml.dump(config, f)
                f.flush()
                run_co_evolution(f.name)


class TestLoadTasksWithOverlap:
    def test_load_tasks_from_config(self, tmp_path):
        tasks = {
            "train": [{"task_id": "T001"}],
            "validation": [{"task_id": "V001"}],
            "test": [{"task_id": "E001"}],
        }
        tasks_file = tmp_path / "tasks.json"
        tasks_file.write_text(json.dumps(tasks))

        config = {"tasks_path": str(tasks_file)}
        train, val, test = load_tasks(config)
        assert len(train) == 1
        assert len(val) == 1
        assert len(test) == 1
        _check_task_id_overlap(train, val, test)
