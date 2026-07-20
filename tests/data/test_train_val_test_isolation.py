from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from training.run_co_evolution import load_tasks, _check_task_id_overlap


def _write_tasks_file(tasks_dict, tmp_path):
    p = tmp_path / "tasks.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(tasks_dict, f)
    return str(p)


class TestLoadTasks:
    def test_returns_non_overlapping_ids(self, tmp_path):
        tasks = {
            "train": [{"task_id": "T001", "goal": "g1"}],
            "validation": [{"task_id": "V001", "goal": "g2"}],
            "test": [{"task_id": "E001", "goal": "g3"}],
        }
        path = _write_tasks_file(tasks, tmp_path)
        config = {"tasks_path": path}
        train, val, test = load_tasks(config)
        train_ids = {t["task_id"] for t in train}
        val_ids = {t["task_id"] for t in val}
        test_ids = {t["task_id"] for t in test}
        assert train_ids & val_ids == set()
        assert train_ids & test_ids == set()
        assert val_ids & test_ids == set()

    def test_returns_three_lists(self, tmp_path):
        tasks = {
            "train": [{"task_id": "T001", "goal": "g1"}],
            "validation": [{"task_id": "V001", "goal": "g2"}],
            "test": [{"task_id": "E001", "goal": "g3"}],
        }
        path = _write_tasks_file(tasks, tmp_path)
        config = {"tasks_path": path}
        train, val, test = load_tasks(config)
        assert isinstance(train, list)
        assert isinstance(val, list)
        assert isinstance(test, list)

    def test_default_tasks_file(self):
        config = {}
        train, val, test = load_tasks(config)
        train_ids = {t["task_id"] for t in train}
        val_ids = {t["task_id"] for t in val}
        test_ids = {t["task_id"] for t in test}
        assert train_ids & val_ids == set()
        assert train_ids & test_ids == set()
        assert val_ids & test_ids == set()


class TestCheckTaskIdOverlap:
    def test_raises_on_train_val_overlap(self):
        train = [{"task_id": "T001"}]
        val = [{"task_id": "T001"}]
        test = [{"task_id": "E001"}]
        with pytest.raises(ValueError, match="overlap"):
            _check_task_id_overlap(train, val, test)

    def test_raises_on_train_test_overlap(self):
        train = [{"task_id": "T001"}]
        val = [{"task_id": "V001"}]
        test = [{"task_id": "T001"}]
        with pytest.raises(ValueError, match="overlap"):
            _check_task_id_overlap(train, val, test)

    def test_raises_on_val_test_overlap(self):
        train = [{"task_id": "T001"}]
        val = [{"task_id": "V001"}]
        test = [{"task_id": "V001"}]
        with pytest.raises(ValueError, match="overlap"):
            _check_task_id_overlap(train, val, test)

    def test_no_overlap_passes(self):
        train = [{"task_id": "T001"}]
        val = [{"task_id": "V001"}]
        test = [{"task_id": "E001"}]
        _check_task_id_overlap(train, val, test)


class TestValTasksUsedForEvaluation:
    def test_val_not_test_ids(self, tmp_path):
        config = {}
        train, val, test = load_tasks(config)
        val_ids = {t["task_id"] for t in val}
        test_ids = {t["task_id"] for t in test}
        assert val_ids != test_ids
        assert all(t["task_id"].startswith("V") for t in val)
        assert all(t["task_id"].startswith("E") for t in test)
