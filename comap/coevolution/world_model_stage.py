from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

from common import write_jsonl, read_jsonl


def build_wm_dataset(
    records: list[dict],
    output_dir: str | Path,
    *,
    round_id: int = 0,
    prev_output_dir: str | Path | None = None,
) -> str:
    output_dir = Path(output_dir)
    wm_train_jsonl = str(output_dir / "wm_train.jsonl")
    write_jsonl(records, wm_train_jsonl)

    if round_id > 0 and prev_output_dir is not None:
        prev_replay_jsonl = Path(prev_output_dir) / "wm_replay_transitions.jsonl"
        if prev_replay_jsonl.exists():
            prev_replay_records = list(read_jsonl(str(prev_replay_jsonl)))
            if prev_replay_records:
                combined = list(read_jsonl(wm_train_jsonl)) + prev_replay_records
                write_jsonl(combined, wm_train_jsonl)

    return wm_train_jsonl


def train_and_evaluate_world_model(
    *,
    model,
    tokenizer,
    train_dataset,
    env,
    val_tasks,
    config,
    output_dir,
    **kwargs,
) -> dict:
    from training.run_customer_world_model import train_world_model, evaluate_world_model

    wm_cfg = config.get("world_model", {})
    result = train_world_model(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        output_dir=output_dir,
        ema_momentum=wm_cfg.get("ema_momentum", 0.99),
        distill_weight=wm_cfg.get("distill_weight", 0.0),
        learning_rate=wm_cfg.get("learning_rate", 2e-5),
        epochs=wm_cfg.get("epochs_per_round", wm_cfg.get("epochs", 1)),
        batch_size=wm_cfg.get("batch_size", 4),
        seed=config.get("experiment", {}).get("seed", 42),
        **kwargs,
    )
    return result
