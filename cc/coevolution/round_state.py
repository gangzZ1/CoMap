from __future__ import annotations

import json
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional


@dataclass
class RoundState:
    round_id: int
    completed: bool = False
    policy_checkpoint: str = ""
    world_model_checkpoint: str = ""
    ema_teacher_checkpoint: str = ""
    train_task_ids_hash: str = ""
    test_task_ids_hash: str = ""
    config_hash: str = ""
    random_seed: int = 42
    completed_stages: list[str] = field(default_factory=list)
    timestamp: float = 0.0

    def __post_init__(self):
        if self.timestamp == 0.0:
            self.timestamp = time.time()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RoundState":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save(self, path: str | Path) -> None:
        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False, indent=2)

    @classmethod
    def load(cls, path: str | Path) -> "RoundState":
        with Path(path).expanduser().resolve().open("r", encoding="utf-8") as f:
            data = json.load(f)
        return cls.from_dict(data)


def compute_task_ids_hash(task_ids: list[str]) -> str:
    import hashlib
    canonical = json.dumps(sorted(task_ids), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def compute_config_hash(config: dict[str, Any]) -> str:
    import hashlib
    canonical = json.dumps(config, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
