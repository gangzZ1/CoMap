from __future__ import annotations

from typing import Any

from training.run_customer_sft import train_policy_sft as _train_sft
from training.run_co_evolution import _split_sft_train_val


def build_verified_policy_dataset(
    records: list[dict],
    *,
    config: dict,
    env=None,
    tool_schemas=None,
    world_model=None,
    world_model_tokenizer=None,
    goal_conditions_map: dict | None = None,
    **kwargs,
) -> list[dict]:
    from training.run_co_evolution import build_sft_data

    features = config.get("features", {})
    return build_sft_data(
        records,
        use_verified_corrections=features.get("use_verified_corrections", True),
        use_world_model=features.get("use_world_model", False) and world_model is not None,
        world_model=world_model,
        world_model_tokenizer=world_model_tokenizer,
        env=env,
        tool_schemas=tool_schemas,
        sop_rules_path=config.get("sop_rules_path"),
        goal_conditions_map=goal_conditions_map,
    )["sft_records"]


def train_policy(
    *,
    model,
    tokenizer,
    sft_records: list[dict],
    config: dict,
    output_dir: str,
    **kwargs,
) -> dict:
    policy_cfg = config.get("policy", {})
    sft_train, sft_val = _split_sft_train_val(sft_records, val_ratio=0.1)
    return _train_sft(
        model=model,
        tokenizer=tokenizer,
        train_records=sft_train,
        val_records=sft_val,
        output_dir=output_dir,
        learning_rate=policy_cfg.get("learning_rate", 1e-4),
        epochs=policy_cfg.get("epochs", 2),
        batch_size=policy_cfg.get("batch_size", 4),
        success_sample_weight=policy_cfg.get("success_sample_weight", 1.0),
        correction_sample_weight=policy_cfg.get("correction_sample_weight", 1.5),
        seed=config.get("experiment", {}).get("seed", 42),
    )
