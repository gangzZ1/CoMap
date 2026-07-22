from __future__ import annotations

from typing import Any, Optional


def validate_coevolution_config(
    config: dict[str, Any],
    env: Optional[object] = None,
) -> list[str]:
    errors: list[str] = []

    features = config.get("features", {})
    planning_cfg = config.get("planning", {})
    gate_cfg = config.get("uncertainty_gate", {})
    wm_cfg = config.get("world_model", {})
    policy_cfg = config.get("policy", {})

    use_world_model = features.get("use_world_model", False)
    use_ema = features.get("use_ema_distillation", False)
    use_gate = features.get("use_disagreement_gate", False)
    use_planning = features.get("use_planning", False)
    use_replay = features.get("use_counterfactual_replay", False)

    if use_ema and not use_world_model:
        errors.append(
            "use_ema_distillation=true requires use_world_model=true"
        )

    if use_gate and not use_world_model:
        errors.append(
            "use_disagreement_gate=true requires use_world_model=true"
        )

    if use_gate and not use_ema:
        errors.append(
            "use_disagreement_gate=true requires use_ema_distillation=true"
        )

    if use_replay:
        if env is not None and not (
            hasattr(env, "export_state") and hasattr(env, "import_state")
        ):
            errors.append(
                "use_counterfactual_replay=true requires environment to support export_state/import_state"
            )

    if use_planning:
        num_candidates = planning_cfg.get("num_candidates", 1)
        if num_candidates < 2:
            errors.append(
                "num_candidates must be >= 2 when use_planning=true"
            )

    low = gate_cfg.get("low_threshold", 0.15)
    high = gate_cfg.get("high_threshold", 0.35)

    if not (0 <= low < high <= 1):
        errors.append(
            f"gate thresholds invalid: require 0 <= low_threshold ({low}) < high_threshold ({high}) <= 1"
        )

    if use_ema and not wm_cfg.get("use_lora", False):
        if not wm_cfg.get("allow_full_finetune", False):
            errors.append(
                "use_ema_distillation=true requires world_model.use_lora=true (or set world_model.allow_full_finetune=true to override)"
            )

    policy_path = policy_cfg.get("model_name_or_path")
    if not policy_path:
        errors.append(
            "policy.model_name_or_path must be set before model loading"
        )

    wm_path = wm_cfg.get("model_name_or_path")
    if use_world_model and not wm_path and not policy_path:
        errors.append(
            "world_model.model_name_or_path must be set when use_world_model=true and no fallback policy path exists"
        )

    return errors


def validate_coevolution_config_or_raise(
    config: dict[str, Any],
    env: Optional[object] = None,
) -> None:
    errors = validate_coevolution_config(config, env=env)
    if errors:
        raise ValueError(
            "Coevolution config validation failed:\n" + "\n".join(f"  - {e}" for e in errors)
        )
