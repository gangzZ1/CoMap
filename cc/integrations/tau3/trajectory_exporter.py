from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from common import write_jsonl

from customer_service.schemas import CustomerServiceStepRecord, SCHEMA_VERSION


class TrajectoryExporter:
    def __init__(self, output_dir: str | Path):
        self._output_dir = Path(output_dir).expanduser().resolve()
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._records: list[dict[str, Any]] = []

    def add_record(self, record: CustomerServiceStepRecord) -> None:
        self._records.append(record.to_dict())

    def export_jsonl(self, filename: str = "trajectory.jsonl") -> Path:
        path = self._output_dir / filename
        write_jsonl(self._records, str(path))
        return path

    def export_json(self, filename: str = "trajectory.json") -> Path:
        path = self._output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            json.dump(
                {"schema_version": SCHEMA_VERSION, "records": self._records},
                f,
                indent=2,
                ensure_ascii=False,
            )
        return path

    @property
    def num_records(self) -> int:
        return len(self._records)

    def clear(self) -> None:
        self._records.clear()
