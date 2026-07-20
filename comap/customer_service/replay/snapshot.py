from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any


@dataclass
class ReplaySnapshot:
    task_id: str
    episode_id: str
    step_id: int
    environment_state: dict[str, Any]
    user_simulator_state: dict[str, Any]
    belief_state: dict[str, Any]
    dialogue_history: list[dict[str, str]]
    rng_state: dict[str, Any]
    state_hash: str = ""

    def __post_init__(self):
        if not self.state_hash:
            self.state_hash = self._compute_hash()

    def _compute_hash(self) -> str:
        canonical = json.dumps({
            "task_id": self.task_id,
            "episode_id": self.episode_id,
            "step_id": self.step_id,
            "environment_state": self.environment_state,
            "user_simulator_state": self.user_simulator_state,
            "belief_state": self.belief_state,
            "dialogue_history": self.dialogue_history,
            "rng_state": self.rng_state,
        }, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ReplaySnapshot":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    @classmethod
    def capture(
        cls,
        *,
        task_id: str,
        episode_id: str,
        step_id: int,
        env,
        user_simulator,
        belief_state: dict[str, Any],
        dialogue_history: list[dict[str, str]],
    ) -> "ReplaySnapshot":
        env_state = copy.deepcopy(env.export_state())
        user_sim_state = copy.deepcopy(user_simulator.export_state())
        belief_copy = copy.deepcopy(belief_state)
        dialogue_copy = copy.deepcopy(dialogue_history)
        rng_state = cls._capture_rng_state()

        return cls(
            task_id=task_id,
            episode_id=episode_id,
            step_id=step_id,
            environment_state=env_state,
            user_simulator_state=user_sim_state,
            belief_state=belief_copy,
            dialogue_history=dialogue_copy,
            rng_state=rng_state,
        )

    @staticmethod
    def _capture_rng_state() -> dict[str, Any]:
        import random
        return {
            "python_rng": random.getstate(),
        }

    @staticmethod
    def _restore_rng_state(rng_state: dict[str, Any]) -> None:
        import random
        if "python_rng" in rng_state:
            random.setstate(rng_state["python_rng"])

    def restore(self, env, user_simulator) -> dict[str, Any]:
        env.import_state(copy.deepcopy(self.environment_state))
        user_simulator.import_state(copy.deepcopy(self.user_simulator_state))
        self._restore_rng_state(self.rng_state)
        return copy.deepcopy(self.belief_state)


def save_snapshot(snapshot: ReplaySnapshot, output_dir: str | Path) -> Path:
    output_path = Path(output_dir).expanduser().resolve()
    output_path.mkdir(parents=True, exist_ok=True)
    snapshot_path = output_path / f"{snapshot.task_id}_{snapshot.step_id}_{snapshot.state_hash}.json"
    with snapshot_path.open("w", encoding="utf-8") as f:
        json.dump(snapshot.to_dict(), f, ensure_ascii=False, indent=2)
    return snapshot_path


def load_snapshot(snapshot_path: str | Path) -> ReplaySnapshot:
    with Path(snapshot_path).expanduser().resolve().open("r", encoding="utf-8") as f:
        data = json.load(f)
    return ReplaySnapshot.from_dict(data)
