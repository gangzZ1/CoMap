from __future__ import annotations

from typing import Any

from common import write_jsonl


def rollout_training_tasks(
    config: dict,
    env,
    tasks: list[dict],
    model,
    tokenizer,
    output_dir,
    **kwargs,
) -> list[dict]:
    from training.run_co_evolution import rollout

    return rollout(model, tokenizer, env, tasks, config, output_dir=output_dir, **kwargs)
