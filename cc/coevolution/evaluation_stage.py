from __future__ import annotations

from typing import Any

from training.run_co_evolution import _evaluate


def evaluate_on_validation(
    *,
    model,
    tokenizer,
    env,
    val_tasks: list[dict],
    config: dict,
    output_dir: str,
    **kwargs,
) -> dict:
    return _evaluate(model, tokenizer, env, val_tasks, config, output_dir=output_dir, **kwargs)
