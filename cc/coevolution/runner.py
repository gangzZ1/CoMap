from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

import torch

from common import ProjectLayout, write_json, write_jsonl, read_jsonl
from coevolution.round_state import RoundState, compute_config_hash, compute_task_ids_hash


class CoEvolutionRunner:
    def __init__(self, config: dict[str, Any], output_dir: str | Path):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.features = config.get("features", {})
        self.round_states: list[RoundState] = []
        self.all_round_metrics: list[dict[str, Any]] = []
        self._config_hash = compute_config_hash(config)

    def run_all_rounds(
        self,
        *,
        env,
        train_tasks: list[dict],
        val_tasks: list[dict],
        test_tasks: list[dict],
        policy_model_path: str,
        wm_model_path: str | None = None,
        base_metrics: dict[str, Any] | None = None,
        resume_from_round: int | None = None,
        base_model=None,
        base_tokenizer=None,
    ) -> dict[str, Any]:
        from training.run_co_evolution import (
            _load_policy_model,
            _evaluate,
            _check_task_id_overlap,
        )
        from customer_service.policy_metrics import compute_cost_metrics, aggregate_round_metrics
        from coevolution.config_validation import validate_coevolution_config_or_raise

        validate_coevolution_config_or_raise(self.config, env=env)

        num_rounds = self.config.get("experiment", {}).get("num_rounds", 1)
        if not self.features.get("use_multi_round", False):
            num_rounds = 1

        start_round = 0
        if resume_from_round is not None:
            start_round = resume_from_round
            self._validate_resume(resume_from_round, train_tasks, val_tasks)

        if base_metrics is None:
            base_model, base_tokenizer = _load_policy_model(policy_model_path)
            base_eval_dir = self.output_dir / "base_eval"
            base_metrics = _evaluate(base_model, base_tokenizer, env, val_tasks, self.config, policy_label="base", output_dir=base_eval_dir)
            write_json(base_metrics, self.output_dir / "base_metrics.json")

        for round_id in range(start_round, num_rounds):
            print(f"\n{'=' * 60}")
            print(f"CO-EVOLUTION ROUND {round_id}")
            print(f"{'=' * 60}")

            round_metrics = self.run_round(
                round_id,
                env=env,
                train_tasks=train_tasks,
                val_tasks=val_tasks,
                policy_model_path=policy_model_path,
                wm_model_path=wm_model_path,
                base_model=base_model,
                base_tokenizer=base_tokenizer,
            )
            if round_metrics is not None:
                self.all_round_metrics.append(round_metrics)

        final_test_metrics = self._final_test_evaluation(
            num_rounds=num_rounds,
            env=env,
            test_tasks=test_tasks,
            policy_model_path=policy_model_path,
        )

        final_policy_metrics = self.all_round_metrics[-1]["policy_metrics"] if self.all_round_metrics else base_metrics
        aggregated = aggregate_round_metrics(self.all_round_metrics)

        summary = {
            "base_metrics": base_metrics,
            "rounds": self.all_round_metrics,
            "aggregated": aggregated,
            "final_policy_metrics": final_policy_metrics,
            "final_test_metrics": final_test_metrics,
            "features": self.features,
            "num_rounds_completed": len(self.all_round_metrics),
            "test_invocation_count": 1 if final_test_metrics is not None else 0,
        }
        write_json(summary, self.output_dir / "summary.json")
        return summary

    def run_round(
        self,
        round_id: int,
        *,
        env,
        train_tasks: list[dict],
        val_tasks: list[dict],
        policy_model_path: str,
        wm_model_path: str | None = None,
        base_model=None,
        base_tokenizer=None,
    ) -> dict[str, Any] | None:
        from training.run_co_evolution import (
            _load_policy_model,
            _load_round_checkpoint,
            _evaluate,
            _save_round_checkpoint,
            _split_sft_train_val,
            _get_goal_conditions,
            rollout,
            build_sft_data,
        )
        from customer_service.policy_metrics import compute_cost_metrics, compute_gate_metrics, compute_replay_metrics

        round_dir = self.output_dir / f"round_{round_id}"
        round_dir.mkdir(parents=True, exist_ok=True)
        round_start = time.time()

        wm_cfg = self.config.get("world_model", {})
        policy_cfg = self.config.get("policy", {})
        use_world_model = self.features.get("use_world_model", False)
        use_ema_distillation = self.features.get("use_ema_distillation", False)
        tool_schemas = env.tool_schemas if hasattr(env, "tool_schemas") else {}

        model, tokenizer, prev_wm_model, prev_wm_tokenizer, prev_ema_teacher = self._stage0_load_previous(
            round_id, policy_model_path=policy_model_path,
            wm_model_path=wm_model_path,
        )

        disable_gate_for_round0 = (
            round_id == 0
            and self.features.get("use_disagreement_gate", False)
            and prev_wm_model is None
        )
        if disable_gate_for_round0:
            print(f"  [R{round_id}] Bootstrap mode: gate disabled for Round 0 (no trained WM). "
                  "Use warm_start_path in WM config to enable gate from Round 0.")

        train_records = self._stage1_rollout(
            round_id, model, tokenizer, env, train_tasks, round_dir,
            wm_model=prev_wm_model, wm_tokenizer=prev_wm_tokenizer, ema_teacher=prev_ema_teacher,
            disable_gate=disable_gate_for_round0,
        )

        wm_train_jsonl = self._stage2_build_wm_data(
            round_id, train_records, round_dir,
        )

        wm_training_seconds = 0.0
        wm_model = prev_wm_model
        wm_tokenizer = prev_wm_tokenizer
        wm_train_result = None
        wm_eval_result = None

        current_ema_teacher = None
        if use_world_model and len(train_records) > 0:
            wm_model, wm_tokenizer, wm_train_result, wm_eval_result, wm_training_seconds, current_ema_teacher = self._stage3_train_wm(
                round_id, train_records, round_dir, env, val_tasks, model, tokenizer,
                wm_model_path=wm_model_path or policy_model_path,
                use_ema_distillation=use_ema_distillation,
            )

        gate_records_from_trajectories, replay_records = self._stage4_planning_gate_replay(
            round_id, train_records, wm_model, wm_tokenizer, env,
            wm_train_result, round_dir, tool_schemas,
            disable_gate=disable_gate_for_round0,
            policy_model=model, policy_tokenizer=tokenizer,
            current_ema_teacher=current_ema_teacher,
        )

        gate_records = self._collect_online_gate_records(train_records, gate_records_from_trajectories)

        sft_result = self._stage4_build_verified_sft(
            round_id, train_records, env, tool_schemas, wm_model, wm_tokenizer, round_dir,
        )
        sft_records = sft_result["sft_records"]
        error_code_dist = sft_result["error_code_distribution"]
        success_samples = [r for r in sft_records if r.get("sample_type") == "success"]
        correction_samples = [r for r in sft_records if r.get("sample_type") == "correction"]

        if len(sft_records) == 0:
            print(f"  [R{round_id}] WARNING: No SFT data generated. Skipping policy training.")
            current_policy_ckpt = f"round_{round_id - 1}" if round_id > 0 else "base"
            from customer_service.policy_metrics import compute_effect_metrics, compute_gate_metrics, compute_replay_metrics
            round_metrics = {
                "round_id": round_id,
                "policy_metrics": _evaluate(model, tokenizer, env, val_tasks, self.config, policy_label=current_policy_ckpt, output_dir=round_dir / "eval"),
                "effect_metrics": compute_effect_metrics(train_records),
                "sft_data_stats": {"total": 0, "success": 0, "correction": 0, "error_code_distribution": error_code_dist},
                "cost_metrics": compute_cost_metrics(num_trajectories=len(train_tasks)),
                "gate_metrics": compute_gate_metrics(gate_records),
                "replay_metrics": compute_replay_metrics(replay_records),
                "features": self.features,
            }
            _save_round_checkpoint(
                self.output_dir, round_id,
                policy_model=model, policy_tokenizer=tokenizer,
                wm_model=wm_model, wm_tokenizer=wm_tokenizer,
                wm_train_result=wm_train_result,
                round_metrics=round_metrics, config=self.config,
            )
            state = RoundState(
                round_id=round_id,
                completed=True,
                completed_stages=["rollout", "wm_data", "eval"],
                config_hash=self._config_hash,
            )
            self.save_round_state(round_id, state)
            return round_metrics

        train_result, policy_training_seconds, adapter_hash_before, adapter_hash_after = self._stage5_lora_sft(
            round_id, model, tokenizer, sft_records, round_dir, policy_cfg,
        )

        trained_model, trained_tokenizer = self._reload_trained_policy(
            policy_model_path, round_dir,
        )

        round_policy_metrics = self._stage6_evaluate(
            round_id, trained_model, trained_tokenizer, env, val_tasks, round_dir,
        )

        round_metrics = self._stage7_save_checkpoint(
            round_id, round_dir,
            trained_model=trained_model, trained_tokenizer=trained_tokenizer,
            wm_model=wm_model, wm_tokenizer=wm_tokenizer,
            wm_train_result=wm_train_result,
            policy_train_result=train_result,
            round_policy_metrics=round_policy_metrics,
            sft_records=sft_records, success_samples=success_samples,
            correction_samples=correction_samples, error_code_dist=error_code_dist,
            gate_records=gate_records, replay_records=replay_records,
            wm_training_seconds=wm_training_seconds,
            policy_training_seconds=policy_training_seconds,
            adapter_hash_before=adapter_hash_before,
            adapter_hash_after=adapter_hash_after,
            wm_eval_result=wm_eval_result,
            wm_train_result_for_metrics=wm_train_result,
            train_result_for_metrics=train_result,
            round_start=round_start,
            train_records=train_records,
            val_records=None,
            train_tasks=train_tasks,
        )

        state = RoundState(
            round_id=round_id,
            completed=True,
            policy_checkpoint=str(round_dir / "policy"),
            world_model_checkpoint=str(round_dir / "world_model_student") if wm_model is not None else "",
            ema_teacher_checkpoint=str(round_dir / "world_model_ema" / "ema_teacher_lora.pt") if wm_train_result else "",
            config_hash=self._config_hash,
            completed_stages=[
                "load_previous", "rollout", "build_wm_data",
                "train_wm", "planning_gate_replay", "build_sft",
                "lora_sft", "evaluate", "save_checkpoint",
            ],
        )
        self.save_round_state(round_id, state)
        return round_metrics

    def _stage0_load_previous(
        self,
        round_id: int,
        *,
        policy_model_path: str,
        wm_model_path: str | None = None,
    ):
        from training.run_co_evolution import _load_policy_model, _load_round_checkpoint

        if round_id == 0:
            model, tokenizer = _load_policy_model(policy_model_path)
        else:
            prev_round_dir = self.output_dir / f"round_{round_id - 1}"
            if (prev_round_dir / "policy" / "adapter_config.json").exists():
                model, tokenizer = _load_round_checkpoint(
                    self.output_dir, round_id - 1, base_model_path=policy_model_path,
                )
            else:
                model, tokenizer = _load_policy_model(policy_model_path)

        wm_model = None
        wm_tokenizer = None
        ema_teacher = None
        prev_wm_student_dir = self.output_dir / f"round_{round_id - 1}" / "world_model_student" if round_id > 0 else None

        if prev_wm_student_dir and prev_wm_student_dir.exists():
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            wm_cfg = self.config.get("world_model", {})
            wm_base_path = wm_model_path or policy_model_path
            wm_tokenizer = AutoTokenizer.from_pretrained(wm_base_path, trust_remote_code=True)
            if wm_tokenizer.pad_token is None:
                wm_tokenizer.pad_token = wm_tokenizer.eos_token
            wm_model = AutoModelForCausalLM.from_pretrained(
                wm_base_path, trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            use_wm_lora = wm_cfg.get("use_lora", False)
            if use_wm_lora and (prev_wm_student_dir / "adapter_config.json").exists():
                from peft import PeftModel
                wm_model = PeftModel.from_pretrained(wm_model, str(prev_wm_student_dir), is_trainable=False)
                if torch.cuda.is_available():
                    wm_model.cuda()
                wm_model.eval()
            print(f"  [R{round_id}] Stage 0: Loaded previous WM from {prev_wm_student_dir}")

            prev_ema_path = self.output_dir / f"round_{round_id - 1}" / "world_model_ema" / "ema_teacher_lora.pt"
            if prev_ema_path.exists() and use_wm_lora and hasattr(wm_model, "base_model"):
                from world_model.ema import LoRAEMATeacher
                try:
                    ema_teacher = LoRAEMATeacher.from_checkpoint(
                        wm_model, str(prev_ema_path),
                        device=next(wm_model.parameters()).device if list(wm_model.parameters()) else None,
                    )
                    print(f"  [R{round_id}] Stage 0: Loaded previous EMA teacher from {prev_ema_path}")
                except Exception as e:
                    print(f"  [R{round_id}] Stage 0: Could not load EMA teacher: {e}")
        else:
            print(f"  [R{round_id}] Stage 0: No previous WM checkpoint (round_id={round_id})")

        warm_start_path = self.config.get("world_model", {}).get("warm_start_path")
        if round_id == 0 and warm_start_path:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            wm_cfg = self.config.get("world_model", {})
            wm_tokenizer = AutoTokenizer.from_pretrained(wm_model_path or policy_model_path, trust_remote_code=True)
            if wm_tokenizer.pad_token is None:
                wm_tokenizer.pad_token = wm_tokenizer.eos_token
            wm_model = AutoModelForCausalLM.from_pretrained(
                wm_model_path or policy_model_path, trust_remote_code=True,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            )
            use_wm_lora = wm_cfg.get("use_lora", False)
            warm_start_path_obj = Path(warm_start_path)
            if use_wm_lora and (warm_start_path_obj / "adapter_config.json").exists():
                from peft import PeftModel
                wm_model = PeftModel.from_pretrained(wm_model, str(warm_start_path_obj), is_trainable=False)
                if torch.cuda.is_available():
                    wm_model.cuda()
                wm_model.eval()
            print(f"  [R{round_id}] Stage 0: Warm-start WM loaded from {warm_start_path}")

        return model, tokenizer, wm_model, wm_tokenizer, ema_teacher

    def _stage1_rollout(
        self,
        round_id: int,
        model,
        tokenizer,
        env,
        train_tasks: list[dict],
        round_dir: Path,
        *,
        wm_model=None,
        wm_tokenizer=None,
        ema_teacher=None,
        disable_gate: bool = False,
    ) -> list[dict[str, Any]]:
        from training.run_co_evolution import rollout

        use_gate = self.features.get("use_disagreement_gate", False)
        has_wm_for_gate = wm_model is not None and wm_tokenizer is not None

        if use_gate and not has_wm_for_gate and not disable_gate:
            raise ValueError(
                "use_disagreement_gate=true but no WM/EMA available for online gating. "
                "Either provide a warm_start_path for Round 0 or ensure previous round WM checkpoint exists."
            )

        effective_disable_gate = disable_gate or not has_wm_for_gate
        if effective_disable_gate and use_gate:
            print(f"  [R{round_id}] Stage 1: GATE DISABLED (no trained WM available); using bootstrap mode")
        elif has_wm_for_gate and use_gate:
            print(f"  [R{round_id}] Stage 1: GATE ENABLED — Student-EMA disagreement will gate actions online")

        print(f"  [R{round_id}] Stage 1: Online verified planning Rollout...")

        current_policy_ckpt = f"round_{round_id - 1}" if round_id > 0 else "base"
        rollout_dir = round_dir / "train_rollout"

        planner = None
        if self.features.get("use_planning", False):
            from customer_service.planning.planner import VerifiedActionPlanner
            planner = VerifiedActionPlanner(config=self.config, tool_schemas=env.tool_schemas if hasattr(env, "tool_schemas") else {})
            if effective_disable_gate:
                planner.use_gate = False

        train_records = rollout(
            model, tokenizer, env, train_tasks, self.config,
            round_id=round_id, policy_ckpt=current_policy_ckpt, output_dir=rollout_dir,
            planner=planner,
            world_model=wm_model if not effective_disable_gate else None,
            world_model_tokenizer=wm_tokenizer if not effective_disable_gate else None,
            ema_teacher=ema_teacher if not effective_disable_gate else None,
        )
        write_jsonl(train_records, str(round_dir / "rollout.jsonl"))
        print(f"  Collected {len(train_records)} step records from {len(train_tasks)} tasks")
        return train_records

    def _stage2_build_wm_data(
        self,
        round_id: int,
        train_records: list[dict],
        round_dir: Path,
    ) -> str:
        print(f"  [R{round_id}] Stage 2: Build real WM data and replay WM data...")
        wm_train_jsonl = str(round_dir / "wm_train.jsonl")
        write_jsonl(train_records, wm_train_jsonl)

        if round_id > 0:
            prev_replay_jsonl = self.output_dir / f"round_{round_id - 1}" / "wm_replay_transitions.jsonl"
            if prev_replay_jsonl.exists():
                prev_replay_records = list(read_jsonl(str(prev_replay_jsonl)))
                if prev_replay_records:
                    combined = list(read_jsonl(wm_train_jsonl)) + prev_replay_records
                    write_jsonl(combined, wm_train_jsonl)
        return wm_train_jsonl

    def _stage3_train_wm(
        self,
        round_id: int,
        train_records: list[dict],
        round_dir: Path,
        env,
        val_tasks: list[dict],
        model,
        tokenizer,
        *,
        wm_model_path: str,
        use_ema_distillation: bool = False,
    ) -> tuple:
        from training.run_co_evolution import rollout as _rollout
        from training.run_customer_world_model import train_world_model, evaluate_world_model
        from world_model.customer_service_dataset import CustomerServiceWorldModelDataset

        wm_cfg = self.config.get("world_model", {})
        distill_weight = wm_cfg.get("distill_weight", 0.0) if use_ema_distillation else 0.0
        ema_label = "EMA ON" if distill_weight > 0 else "EMA OFF"

        print(f"  [R{round_id}] Stage 3: Train Student WM and update EMA ({ema_label})...")
        wm_train_start = time.time()

        from transformers import AutoModelForCausalLM, AutoTokenizer
        wm_tokenizer = AutoTokenizer.from_pretrained(wm_model_path, trust_remote_code=True)
        if wm_tokenizer.pad_token is None:
            wm_tokenizer.pad_token = wm_tokenizer.eos_token
        wm_model = AutoModelForCausalLM.from_pretrained(
            wm_model_path, trust_remote_code=True,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        )

        use_wm_lora = wm_cfg.get("use_lora", False)
        if use_wm_lora:
            from peft import LoraConfig, get_peft_model
            wm_lora_config = LoraConfig(
                r=wm_cfg.get("lora_rank", 8),
                lora_alpha=wm_cfg.get("lora_alpha", 16),
                lora_dropout=wm_cfg.get("lora_dropout", 0.05),
                target_modules=wm_cfg.get("lora_target_modules", ["q_proj", "v_proj"]),
                task_type="CAUSAL_LM",
            )
            wm_model = get_peft_model(wm_model, wm_lora_config)
            wm_model.print_trainable_parameters()

        if round_id > 0:
            prev_wm_dir = self.output_dir / f"round_{round_id - 1}" / "world_model_student"
            if prev_wm_dir.exists() and (prev_wm_dir / "adapter_config.json").exists():
                from peft import PeftModel as _PeftModel
                if use_wm_lora:
                    base_only = AutoModelForCausalLM.from_pretrained(
                        wm_model_path, trust_remote_code=True,
                        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
                    )
                    wm_model = _PeftModel.from_pretrained(base_only, str(prev_wm_dir), is_trainable=True)
                    if torch.cuda.is_available():
                        wm_model.cuda()
                    print(f"  Loaded previous WM LoRA adapter from {prev_wm_dir}")

        if torch.cuda.is_available():
            wm_model.cuda()

        wm_train_jsonl = str(round_dir / "wm_train.jsonl")
        wm_dataset = CustomerServiceWorldModelDataset(
            wm_train_jsonl, wm_tokenizer,
            max_prompt_length=wm_cfg.get("max_input_length", 2048),
            max_target_length=wm_cfg.get("max_target_length", 256),
        )

        wm_output_dir = round_dir / "world_model"
        wm_resume_from = wm_cfg.get("resume_from")
        if round_id > 0:
            prev_wm_ckpt = self.output_dir / f"round_{round_id - 1}" / "world_model"
            if (prev_wm_ckpt / "trainer_state.json").exists():
                wm_resume_from = str(prev_wm_ckpt)

        wm_train_result = train_world_model(
            model=wm_model,
            tokenizer=wm_tokenizer,
            train_dataset=wm_dataset,
            output_dir=str(wm_output_dir),
            ema_momentum=wm_cfg.get("ema_momentum", 0.99),
            distill_weight=distill_weight,
            distill_temperature=wm_cfg.get("distill_temperature", 2.0),
            consistency_verification_weight=wm_cfg.get("consistency_verification_weight", 0.0),
            learning_rate=wm_cfg.get("learning_rate", 2e-5),
            epochs=wm_cfg.get("epochs_per_round", wm_cfg.get("epochs", 1)),
            batch_size=wm_cfg.get("batch_size", 4),
            gradient_accumulation_steps=wm_cfg.get("gradient_accumulation_steps", 8),
            seed=self.config.get("experiment", {}).get("seed", 42),
            resume_from=wm_resume_from,
            use_lora=use_wm_lora,
            init_mode='next_round_init' if round_id > 0 else 'continue_training',
        )
        wm_training_seconds = time.time() - wm_train_start
        print(f"  WM training complete: {wm_train_result.get('final_metrics', {})}")

        # P0-05: Build EMA teacher from current round training
        current_ema_teacher = None
        if use_ema_distillation and use_wm_lora:
            from world_model.ema import LoRAEMATeacher
            ema_info = wm_train_result.get("ema_checkpoint_info", {})
            ema_path = ema_info.get("ema_teacher_path")
            if ema_path and Path(ema_path).exists():
                try:
                    current_ema_teacher = LoRAEMATeacher.from_checkpoint(
                        wm_model, ema_path,
                        device=next(wm_model.parameters()).device,
                    )
                    print(f"  [R{round_id}] EMA teacher loaded for validation: {ema_path}")
                except Exception as e:
                    if self.features.get("use_disagreement_gate", False):
                        raise RuntimeError(
                            f"Full method requires EMA teacher but loading failed: {e}"
                        ) from e
                    print(f"  [R{round_id}] WARNING: EMA teacher loading failed (gate disabled, continuing): {e}")
            elif self.features.get("use_disagreement_gate", False):
                raise RuntimeError(
                    f"Full method requires EMA teacher but checkpoint not found at {ema_path}"
                )

        print(f"  [R{round_id}] Evaluating world model...")
        current_policy_ckpt = f"round_{round_id - 1}" if round_id > 0 else "base"
        planner = None
        if self.features.get("use_planning", False):
            from customer_service.planning.planner import VerifiedActionPlanner
            planner = VerifiedActionPlanner(config=self.config, tool_schemas=env.tool_schemas if hasattr(env, "tool_schemas") else {})

        val_rollout_dir = round_dir / "val_rollout"
        val_records = _rollout(
            model, tokenizer, env, val_tasks, self.config,
            round_id=round_id, policy_ckpt=current_policy_ckpt, output_dir=val_rollout_dir,
            planner=planner, world_model=wm_model, world_model_tokenizer=wm_tokenizer, ema_teacher=current_ema_teacher,
        )
        wm_eval_dir = round_dir / "wm_eval"
        tool_schemas = env.tool_schemas if hasattr(env, "tool_schemas") else {}
        wm_eval_result = evaluate_world_model(
            model=wm_model,
            tokenizer=wm_tokenizer,
            test_records=val_records,
            env=env,
            tool_schemas=tool_schemas,
            output_dir=str(wm_eval_dir),
        )
        wm_metrics = wm_eval_result.get("metrics", {})
        print(f"  WM eval: json_valid_rate={wm_metrics.get('json_valid_rate_metrics', {}).get('json_valid_rate', 'N/A')}")
        write_json(wm_eval_result, round_dir / "wm_eval_summary.json")

        return wm_model, wm_tokenizer, wm_train_result, wm_eval_result, wm_training_seconds, current_ema_teacher

    def _stage4_planning_gate_replay(
        self,
        round_id: int,
        train_records: list[dict],
        wm_model,
        wm_tokenizer,
        env,
        wm_train_result,
        round_dir: Path,
        tool_schemas: dict,
        *,
        disable_gate: bool = False,
        policy_model=None,
        policy_tokenizer=None,
        current_ema_teacher=None,
    ) -> tuple[list[dict], list[dict]]:
        print(f"  [R{round_id}] Stage 4: Build verified Policy SFT data (planning, gating, replay)...")

        gate_records: list[dict[str, Any]] = []
        replay_records: list[dict[str, Any]] = []

        use_planning = self.features.get("use_planning", False) and wm_model is not None
        use_gate = self.features.get("use_disagreement_gate", False) and wm_model is not None

        if disable_gate:
            print(f"  [R{round_id}] Disabling disagreement gate for Round 0 (no trained WM)")
            use_gate = False

        if not use_planning and not use_gate:
            return gate_records, replay_records

        from customer_service.planning.candidate_generator import CandidateGenerator
        from world_model.disagreement import predict_student_and_ema, apply_confidence_gate, compute_disagreement
        from customer_service.verifiers import ToolVerifier, SOPVerifier
        from integrations.mock_retail.user_simulator import MockRetailUserSimulator

        planning_cfg = self.config.get("planning", {})
        gate_cfg = self.config.get("uncertainty_gate", {})
        high_risk_tools = self.config.get("replay", {}).get("high_risk_tools", ["cancel_order", "issue_refund"])
        sop_rules = tool_schemas

        generator = CandidateGenerator(
            num_candidates=planning_cfg.get("num_candidates", 4),
            temperature=planning_cfg.get("temperature", 0.7),
            top_p=planning_cfg.get("top_p", 0.9),
            tool_schemas=tool_schemas,
        )

        ema_teacher = current_ema_teacher  # P0-05: use EMA from Stage 3 if available
        if use_gate and ema_teacher is None and wm_train_result is not None:
            from world_model.ema import LoRAEMATeacher
            ema_ckpt = Path(wm_train_result.get("output_dir", "")) / "ema_teacher_lora.pt"
            if ema_ckpt.exists() and hasattr(wm_model, "base_model"):
                try:
                    ema_teacher = LoRAEMATeacher.from_checkpoint(
                        wm_model, str(ema_ckpt), device=next(wm_model.parameters()).device,
                    )
                except Exception as e:
                    if self.features.get("use_disagreement_gate", False):
                        raise RuntimeError(
                            f"Full method requires EMA teacher but loading failed: {e}"
                        ) from e
                    print(f"  Warning: could not load LoRA EMA teacher: {e}")
                    ema_teacher = None

        tool_verifier = ToolVerifier(tool_schemas=tool_schemas)
        sop_verifier = SOPVerifier()

        for record in train_records:
            action = record.get("agent_action", {})
            if not action:
                continue

            state = {
                "goal": record.get("goal", ""),
                "dialogue_history": record.get("dialogue_history", []),
                "visible_business_state": record.get("agent_visible_business_state") or record.get("business_state_before", {}),
                "belief_state": record.get("belief_state_before", {}),
                "available_tools": tool_schemas or {},
            }

            if use_gate:
                student_pred, ema_pred = predict_student_and_ema(
                    wm_model, wm_tokenizer, state, action, ema_teacher=ema_teacher,
                )
                weights = gate_cfg.get("weights", {})
                disagreement = compute_disagreement(student_pred, ema_pred, weights=weights)
                gate = apply_confidence_gate(
                    disagreement,
                    low_threshold=gate_cfg.get("low_threshold", 0.15),
                    high_threshold=gate_cfg.get("high_threshold", 0.35),
                    student_prediction=student_pred,
                    ema_prediction=ema_pred,
                    action=action,
                    high_risk_tools=high_risk_tools,
                )
                gate_records.append({
                    "task_id": record.get("task_id", ""),
                    "step_id": record.get("step_id", 0),
                    **gate.to_dict(),
                })

                if gate.decision == "require_replay" and record.get("snapshot_id"):
                    from customer_service.replay.snapshot import load_snapshot
                    from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot

                    # P0-11: Use exact snapshot_path from trajectory record, never guess
                    candidate_paths = []
                    if record.get("snapshot_path"):
                        candidate_paths.append(Path(record["snapshot_path"]))
                    if not candidate_paths or not candidate_paths[0].exists():
                        # Record rejection reason — cannot replay without snapshot
                        replay_records.append({
                            "task_id": record.get("task_id", ""),
                            "step_id": record.get("step_id", 0),
                            "snapshot_id": record.get("snapshot_id", ""),
                            "strictly_better": False,
                            "rejection_reasons": ["snapshot_file_not_found"],
                        })
                        continue

                    snapshot_path = candidate_paths[0]
                    snapshot = load_snapshot(snapshot_path)
                    correction_action = None
                    if use_planning and policy_model is not None and policy_tokenizer is not None:
                        candidates = generator.generate(
                            policy_model, policy_tokenizer, state, num_candidates=1,
                        )
                        for c in candidates:
                            if c.parse_valid and c.action:
                                correction_action = c.action
                                break

                    if correction_action:
                        record_intent = (snapshot.belief_state or {}).get("intent") if isinstance(snapshot.belief_state, dict) else None
                        intent_str = record_intent or "query_order"
                        customer_id = (state.get("visible_business_state") or {}).get("customer_id", "")
                        order_id = (state.get("business_state_before") or {}).get("order_id", "")
                        replay_user_sim = MockRetailUserSimulator(
                            intent=intent_str,
                            customer_id=customer_id,
                            order_id=order_id,
                        )
                        replay_result = compare_actions_from_same_snapshot(
                            snapshot=snapshot,
                            original_action=action,
                            correction_action=correction_action,
                            env=env,
                            user_simulator=replay_user_sim,
                            tool_verifier=tool_verifier,
                            sop_verifier=sop_verifier,
                            tool_schemas=tool_schemas,
                            sop_rules=sop_rules,
                        )
                        replay_records.append({
                            "task_id": record.get("task_id", ""),
                            "step_id": record.get("step_id", 0),
                            "snapshot_id": record.get("snapshot_id", ""),
                            "original_action": action,
                            "correction_action": correction_action,
                            "strictly_better": replay_result.strictly_better,
                            "progress_gain": replay_result.progress_gain,
                            "reward_gain": replay_result.reward_gain,
                            "risk_delta": replay_result.risk_delta,
                            "rejection_reasons": replay_result.rejection_reasons,
                            "original_branch": replay_result.original.to_dict() if hasattr(replay_result, "original") else {},
                            "correction_branch": replay_result.correction.to_dict() if hasattr(replay_result, "correction") else {},
                        })
                        if replay_result.strictly_better:
                            record.setdefault("_replay_verified_correction", correction_action)
                            record.setdefault("_replay_result", {
                                "progress_gain": replay_result.progress_gain,
                                "reward_gain": replay_result.reward_gain,
                            })

        if gate_records:
            write_jsonl(gate_records, str(round_dir / "gate_records.jsonl"))
        if replay_records:
            write_jsonl(replay_records, str(round_dir / "replay_results.jsonl"))
            wm_replay_records = []
            for rr in replay_records:
                # P0-12: Correct branch key names — use actual dict keys
                for branch_key, transition_source in [
                    ("original_branch", "counterfactual_original"),
                    ("correction_branch", "counterfactual_correction"),
                ]:
                    branch = rr.get(branch_key, {})
                    if not branch:
                        continue
                    wm_replay_records.append({
                        "task_id": rr.get("task_id", ""),
                        "episode_id": rr.get("task_id", ""),
                        "step_id": rr.get("step_id", 0),
                        "transition_source": transition_source,
                        "environment_verified": True,
                        "sample_weight": 0.5,
                        "agent_action": branch.get("action", {}),
                        "business_state_before": branch.get("business_state_before", {}),
                        "business_state_after": branch.get("business_state_after", {}),
                        "business_state_delta": branch.get("business_delta", {}),
                        "belief_state_before": rr.get("belief_state_before", {}),
                        "belief_state_after": branch.get("belief_state_after", {}),
                        "tool_result": branch.get("tool_result", {}),
                        "tool_verification": branch.get("tool_verification", {}),
                        "sop_verification": branch.get("sop_verification", {}),
                        "goal_progress": branch.get("goal_progress", 0.0),
                        "business_risk": 0.0,
                        "done": False,
                        "success": False,
                        "goal": "",
                        "dialogue_history": [],
                        "agent_visible_business_state": branch.get("business_state_before", {}),
                    })
            write_jsonl(wm_replay_records, str(round_dir / "wm_replay_transitions.jsonl"))

        return gate_records, replay_records

    def _stage4_build_verified_sft(
        self,
        round_id: int,
        train_records: list[dict],
        env,
        tool_schemas: dict,
        wm_model,
        wm_tokenizer,
        round_dir: Path,
    ) -> dict[str, Any]:
        from training.run_co_evolution import build_sft_data, _get_goal_conditions

        print(f"  [R{round_id}] Stage 4: Build verified Policy SFT data...")
        use_world_model = self.features.get("use_world_model", False) and wm_model is not None
        wm_sft_label = "WM-assisted" if use_world_model else "rule-based"
        print(f"  Correction mode: {wm_sft_label}")

        goal_conditions_map = {}
        for t in train_records:
            gc = _get_goal_conditions(t.get("intent", ""))
            if gc:
                goal_conditions_map[t.get("task_id", "")] = gc

        sft_result = build_sft_data(
            train_records,
            use_verified_corrections=self.features.get("use_verified_corrections", True),
            use_world_model=use_world_model,
            world_model=wm_model,
            world_model_tokenizer=wm_tokenizer,
            env=env,
            tool_schemas=tool_schemas,
            sop_rules_path=self.config.get("sop_rules_path"),
            goal_conditions_map=goal_conditions_map,
        )

        sft_records = sft_result["sft_records"]
        write_jsonl(sft_records, str(round_dir / "sft_data.jsonl"))
        write_jsonl(sft_records, str(round_dir / "policy_sft.jsonl"))
        return sft_result

    def _stage5_lora_sft(
        self,
        round_id: int,
        model,
        tokenizer,
        sft_records: list[dict],
        round_dir: Path,
        policy_cfg: dict,
    ) -> tuple:
        from training.run_co_evolution import _split_sft_train_val
        from training.run_customer_sft import train_policy_sft, prepare_policy_for_lora, compute_adapter_hash

        print(f"  [R{round_id}] Stage 5: LoRA-SFT update Policy...")
        from peft import PeftModel
        is_peft = isinstance(model, PeftModel)
        if not is_peft and policy_cfg.get("use_lora", True):
            adapter_hash_before = None
            model = prepare_policy_for_lora(model, policy_cfg)
        else:
            adapter_hash_before = compute_adapter_hash(model) if is_peft else None

        sft_train, sft_val = _split_sft_train_val(sft_records, val_ratio=0.1)
        write_jsonl(sft_train, str(round_dir / "policy_sft_train.jsonl"))
        write_jsonl(sft_val, str(round_dir / "policy_sft_val.jsonl"))

        lora_output_dir = round_dir / "policy_lora"
        policy_train_start = time.time()
        train_result = train_policy_sft(
            model=model,
            tokenizer=tokenizer,
            train_records=sft_train,
            val_records=sft_val,
            output_dir=str(lora_output_dir),
            learning_rate=policy_cfg.get("learning_rate", 1e-4),
            epochs=policy_cfg.get("epochs", 2),
            batch_size=policy_cfg.get("batch_size", 4),
            gradient_accumulation_steps=policy_cfg.get("gradient_accumulation_steps", 4),
            success_sample_weight=policy_cfg.get("success_sample_weight", 1.0),
            correction_sample_weight=policy_cfg.get("correction_sample_weight", 1.5),
            seed=self.config.get("experiment", {}).get("seed", 42),
        )
        policy_training_seconds = time.time() - policy_train_start
        adapter_hash_after = compute_adapter_hash(model)
        print(f"  Trained policy saved to: {train_result['output_dir']}")
        return train_result, policy_training_seconds, adapter_hash_before, adapter_hash_after

    def _reload_trained_policy(
        self,
        policy_model_path: str,
        round_dir: Path,
    ):
        from training.run_co_evolution import _load_policy_model

        trained_model, trained_tokenizer = _load_policy_model(policy_model_path)
        adapter_config_path = round_dir / "policy_lora" / "adapter_config.json"
        if adapter_config_path.exists():
            from peft import PeftModel
            trained_model = PeftModel.from_pretrained(trained_model, str(round_dir / "policy_lora"))
        if torch.cuda.is_available():
            trained_model.cuda()
        return trained_model, trained_tokenizer

    def _stage6_evaluate(
        self,
        round_id: int,
        trained_model,
        trained_tokenizer,
        env,
        val_tasks: list[dict],
        round_dir: Path,
    ) -> dict[str, Any]:
        from training.run_co_evolution import _evaluate

        print(f"  [R{round_id}] Stage 6: Fixed validation set evaluation...")
        verify_eval_dir = round_dir / "policy_eval"
        round_policy_metrics = _evaluate(
            trained_model, trained_tokenizer, env, val_tasks, self.config,
            policy_label=f"round_{round_id}", output_dir=verify_eval_dir,
        )
        print(f"  Round {round_id} policy: {round_policy_metrics.get('success_count', 0)}/{round_policy_metrics.get('num_episodes', 0)} success ({round_policy_metrics.get('task_success_rate', round_policy_metrics.get('success_rate', 0)):.1%})")
        write_json(round_policy_metrics, round_dir / "validation_metrics.json")
        return round_policy_metrics

    def _stage7_save_checkpoint(
        self,
        round_id: int,
        round_dir: Path,
        *,
        trained_model,
        trained_tokenizer,
        wm_model,
        wm_tokenizer,
        wm_train_result,
        policy_train_result,
        round_policy_metrics: dict,
        sft_records: list[dict],
        success_samples: list[dict],
        correction_samples: list[dict],
        error_code_dist: dict,
        gate_records: list[dict],
        replay_records: list[dict],
        wm_training_seconds: float,
        policy_training_seconds: float,
        adapter_hash_before,
        adapter_hash_after,
        wm_eval_result,
        wm_train_result_for_metrics,
        train_result_for_metrics,
        round_start: float,
        train_records: list[dict] | None = None,
        val_records: list[dict] | None = None,
        train_tasks: list[dict] | None = None,
    ) -> dict[str, Any]:
        from training.run_co_evolution import _save_round_checkpoint
        from customer_service.policy_metrics import compute_cost_metrics, compute_gate_metrics, compute_replay_metrics, compute_effect_metrics, compute_wm_metrics

        print(f"  [R{round_id}] Stage 7: Save all checkpoints, config, metrics and RoundState...")

        _save_round_checkpoint(
            self.output_dir, round_id,
            policy_model=trained_model, policy_tokenizer=trained_tokenizer,
            wm_model=wm_model, wm_tokenizer=wm_tokenizer,
            wm_train_result=wm_train_result,
            policy_train_result=policy_train_result,
            round_metrics=round_policy_metrics, config=self.config,
        )

        train_records = train_records or []
        val_records = val_records or []
        train_tasks_count = len(train_tasks) if train_tasks else len(sft_records)

        val_records_for_effect = val_records if val_records else train_records
        total_planning_model_calls = sum(r.get("planning_model_calls", 0) for r in train_records)
        total_replay_count = sum(r.get("replay_count", 0) for r in train_records)
        avg_candidate_count = total_planning_model_calls / max(len(train_records), 1)
        avg_replay_count = total_replay_count / max(len(train_records), 1)

        round_metrics = {
            "round_id": round_id,
            "policy_metrics": round_policy_metrics,
            "effect_metrics": compute_effect_metrics(train_records, val_records=val_records_for_effect),
            "sft_data_stats": {
                "total": len(sft_records),
                "success": len(success_samples),
                "correction": len(correction_samples),
                "error_code_distribution": error_code_dist,
            },
            "cost_metrics": compute_cost_metrics(
                num_trajectories=train_tasks_count,
                wm_training_seconds=wm_training_seconds,
                policy_training_seconds=policy_training_seconds,
                correction_candidates=len(correction_samples),
                correction_verified=sum(1 for r in correction_samples if r.get("correction_verified")),
                successful_tasks=round_policy_metrics.get("success_count", 0),
                total_inference_tokens=sum(len(str(r.get("raw_model_output", ""))) for r in train_records),
                total_model_calls=total_planning_model_calls + len(train_records),
                policy_call_count=len(train_records),
                wm_call_count=total_planning_model_calls,
                avg_candidate_count=avg_candidate_count,
                avg_replay_count=avg_replay_count,
            ),
            "gate_metrics": compute_gate_metrics(gate_records),
            "replay_metrics": compute_replay_metrics(replay_records),
            "adapter_hash_before": adapter_hash_before,
            "adapter_hash_after": adapter_hash_after,
            "features": self.features,
            "planning_metrics": {
                "candidate_count_per_step": sum(len(g.get("candidate_actions", [])) for g in gate_records) / max(len(gate_records), 1) if gate_records else 0.0,
                "avg_student_ema_disagreement": sum(g.get("total_disagreement", 0.0) for g in gate_records) / max(len(gate_records), 1) if gate_records else 0.0,
                "gate_accept_rate": sum(1 for g in gate_records if g.get("decision") == "accept_prediction") / max(len(gate_records), 1) if gate_records else 0.0,
                "gate_replay_rate": sum(1 for g in gate_records if g.get("decision") == "require_replay") / max(len(gate_records), 1) if gate_records else 0.0,
                "gate_reject_rate": sum(1 for g in gate_records if g.get("decision") == "reject_or_regenerate") / max(len(gate_records), 1) if gate_records else 0.0,
                "replay_pass_rate": sum(1 for r in replay_records if r.get("strictly_better")) / max(len(replay_records), 1) if replay_records else 0.0,
                "strict_improvement_rate": sum(1 for r in replay_records if r.get("strictly_better")) / max(len(replay_records), 1) if replay_records else 0.0,
                "avg_progress_gain": sum(r.get("progress_gain", 0.0) for r in replay_records) / max(len(replay_records), 1) if replay_records else 0.0,
                "avg_reward_gain": sum(r.get("reward_gain", 0.0) for r in replay_records) / max(len(replay_records), 1) if replay_records else 0.0,
            },
            "training_steps": {
                "wm_training_steps": wm_train_result_for_metrics.get("final_metrics", {}).get("global_step", 0) if wm_train_result_for_metrics else 0,
                "policy_training_steps": train_result_for_metrics.get("final_metrics", {}).get("global_step", len(sft_records)) if train_result_for_metrics else 0,
            },
            "round_duration_seconds": time.time() - round_start,
        }
        if wm_eval_result is not None:
            round_metrics["wm_metrics"] = compute_wm_metrics(wm_eval_result, val_records)
        if wm_train_result_for_metrics is not None:
            round_metrics["wm_train_final_metrics"] = wm_train_result_for_metrics.get("final_metrics", {})

        write_json(round_metrics, round_dir / "round_metrics.json")
        return round_metrics

    def _final_test_evaluation(
        self,
        *,
        num_rounds: int,
        env,
        test_tasks: list[dict],
        policy_model_path: str,
    ) -> dict[str, Any] | None:
        from training.run_co_evolution import _load_round_checkpoint, _evaluate

        print(f"\n{'=' * 60}")
        print("FINAL TEST EVALUATION")
        print(f"{'=' * 60}")

        last_round_dir = self.output_dir / f"round_{num_rounds - 1}"
        final_test_metrics = None
        if (last_round_dir / "policy" / "adapter_config.json").exists():
            test_model, test_tokenizer = _load_round_checkpoint(
                self.output_dir, num_rounds - 1, base_model_path=policy_model_path,
            )
            test_eval_dir = self.output_dir / "final_test_eval"
            final_test_metrics = _evaluate(test_model, test_tokenizer, env, test_tasks, self.config, policy_label="final_test", output_dir=test_eval_dir)
            print(f"  Final test: {final_test_metrics.get('success_count', 0)}/{final_test_metrics.get('num_episodes', 0)} success ({final_test_metrics.get('task_success_rate', 0):.1%})")
            write_json(final_test_metrics, self.output_dir / "final_test_metrics.json")
        return final_test_metrics

    def _validate_resume(
        self,
        resume_from_round: int,
        train_tasks: list[dict],
        val_tasks: list[dict],
    ) -> None:
        if resume_from_round == 0:
            return

        prev_round_dir = self.output_dir / f"round_{resume_from_round - 1}"
        if not prev_round_dir.exists():
            raise FileNotFoundError(f"Cannot resume: round {resume_from_round - 1} checkpoint not found at {prev_round_dir}")

        state_path = prev_round_dir / "round_state.json"
        if state_path.exists():
            prev_state = RoundState.load(state_path)
            if not prev_state.completed:
                raise ValueError(f"Cannot resume: round {resume_from_round - 1} did not complete (completed={prev_state.completed})")
            if prev_state.config_hash and prev_state.config_hash != self._config_hash:
                raise ValueError(
                    f"Config hash mismatch: round {resume_from_round - 1} has {prev_state.config_hash}, "
                    f"current config has {self._config_hash}. Cannot resume with different config."
                )

        history_path = prev_round_dir / "round_metrics.json"
        if history_path.exists():
            with open(history_path, "r", encoding="utf-8") as f:
                prev_metrics = json.load(f)
            self.all_round_metrics.append(prev_metrics)

        for rid in range(resume_from_round - 1):
            hist_path = self.output_dir / f"round_{rid}" / "round_metrics.json"
            if hist_path.exists() and rid >= len(self.all_round_metrics):
                with open(hist_path, "r", encoding="utf-8") as f:
                    self.all_round_metrics.insert(rid, json.load(f))

        print(f"Resuming from round {resume_from_round}")

    def _collect_online_gate_records(
        self,
        train_records: list[dict],
        offline_gate_records: list[dict],
    ) -> list[dict]:
        online_gate = []
        for r in train_records:
            planning_trace = r.get("planning_trace")
            if planning_trace and planning_trace.get("selection_source") not in (None, "single_action"):
                # P1-02: Read real disagreement from planning_trace
                sid = planning_trace.get("selected_candidate_id", "")
                disagreements = planning_trace.get("disagreements", {})
                real_disag = disagreements.get(sid, {})
                total_disag_val = real_disag.get("total_disagreement", 0.0) if isinstance(real_disag, dict) else 0.0

                online_gate.append({
                    "task_id": r.get("task_id", ""),
                    "step_id": r.get("step_id", 0),
                    "selection_source": planning_trace.get("selection_source"),
                    "selected_candidate_id": sid,
                    "regeneration_count": planning_trace.get("regeneration_count", 0),
                    "gate_decision": (  # P1-01: unified field name
                        "accept_prediction" if planning_trace.get("selection_source") == "low_disagreement_accept"
                        else "require_replay" if planning_trace.get("selection_source") == "replay_verified"
                        else "reject_or_regenerate" if planning_trace.get("selection_source") == "rejected"
                        else "safe_fallback"
                    ),
                    "total_disagreement": total_disag_val,
                    "source": "online_planner",
                })
        if online_gate:
            return online_gate
        return offline_gate_records

    def _has_previous_wm_checkpoint(self, round_id: int) -> bool:
        if round_id == 0:
            return False
        prev_wm_dir = self.output_dir / f"round_{round_id - 1}" / "world_model_student"
        return prev_wm_dir.exists()

    def save_round_state(self, round_id: int, state: RoundState) -> None:
        self.round_states.append(state)
        state.save(self.output_dir / f"round_{round_id}" / "round_state.json")

    def load_round_state(self, round_id: int) -> RoundState | None:
        state_path = self.output_dir / f"round_{round_id}" / "round_state.json"
        if state_path.exists():
            return RoundState.load(state_path)
        return None
