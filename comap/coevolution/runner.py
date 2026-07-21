from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Optional

from common import write_json, write_jsonl, read_jsonl
from coevolution.round_state import RoundState


class CoEvolutionRunner:
    def __init__(self, config: dict[str, Any], output_dir: str | Path):
        self.config = config
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.features = config.get("features", {})
        self.round_states: list[RoundState] = []

    def run_round(
        self,
        round_id: int,
        *,
        model,
        tokenizer,
        env,
        train_tasks: list[dict],
        val_tasks: list[dict],
        wm_model=None,
        wm_tokenizer=None,
        policy_model_path: str = "",
    ) -> dict[str, Any]:
        from training.run_co_evolution import (
            rollout,
            build_sft_data,
            _evaluate,
            _save_round_checkpoint,
            _split_sft_train_val,
            _get_goal_conditions,
            _classify_transition_source,
            load_config,
        )
        from customer_service.policy_metrics import (
            compute_policy_metrics,
            compute_cost_metrics,
            compute_gate_metrics,
            compute_replay_metrics,
            compute_wm_calibration_metrics,
            aggregate_round_metrics,
        )

        round_dir = self.output_dir / f"round_{round_id}"
        round_dir.mkdir(parents=True, exist_ok=True)

        stage_results: dict[str, Any] = {}
        round_start = time.time()

        # Stage 1: Rollout
        print(f"  [R{round_id}] Stage 1: Rollout...")
        rollout_dir = round_dir / "train_rollout"
        train_records = rollout(
            model, tokenizer, env, train_tasks, self.config,
            round_id=round_id, policy_ckpt=f"round_{round_id}", output_dir=rollout_dir,
        )
        stage_results["num_train_records"] = len(train_records)

        # Stage 2: Build WM dataset
        print(f"  [R{round_id}] Stage 2: Build WM dataset...")
        wm_train_jsonl = str(round_dir / "wm_train.jsonl")
        write_jsonl(train_records, wm_train_jsonl)
        if round_id > 0:
            prev_replay_jsonl = self.output_dir / f"round_{round_id - 1}" / "wm_replay_transitions.jsonl"
            if prev_replay_jsonl.exists():
                prev_replay_records = list(read_jsonl(str(prev_replay_jsonl)))
                if prev_replay_records:
                    combined = list(read_jsonl(wm_train_jsonl)) + prev_replay_records
                    write_jsonl(combined, wm_train_jsonl)

        # Stage 3: Train world model
        wm_train_result = None
        wm_training_seconds = 0.0
        wm_eval_result = None
        wm_cfg = self.config.get("world_model", {})
        use_world_model = self.features.get("use_world_model", False)

        if use_world_model and wm_model is not None and len(train_records) > 0:
            print(f"  [R{round_id}] Stage 3: Train world model...")
            from training.run_customer_world_model import train_world_model, evaluate_world_model
            from world_model.customer_service_dataset import CustomerServiceWorldModelDataset

            wm_dataset = CustomerServiceWorldModelDataset(
                wm_train_jsonl, wm_tokenizer,
                max_prompt_length=wm_cfg.get("max_input_length", 2048),
                max_target_length=wm_cfg.get("max_target_length", 256),
            )
            wm_train_start = time.time()
            wm_train_result = train_world_model(
                model=wm_model, tokenizer=wm_tokenizer, train_dataset=wm_dataset,
                output_dir=str(round_dir / "world_model"),
                **self._wm_train_kwargs(round_id),
            )
            wm_training_seconds = time.time() - wm_train_start

            val_rollout_dir = round_dir / "val_rollout"
            val_records = rollout(model, tokenizer, env, val_tasks, self.config, round_id=round_id, output_dir=val_rollout_dir)
            wm_eval_result = evaluate_world_model(
                model=wm_model, tokenizer=wm_tokenizer,
                test_records=val_records, env=env,
                tool_schemas=env.tool_schemas if hasattr(env, "tool_schemas") else {},
                output_dir=str(round_dir / "wm_eval"),
            )
            write_json(wm_eval_result, round_dir / "wm_eval_summary.json")

            wm_cal_metrics = compute_wm_calibration_metrics(train_records)
            write_json(wm_cal_metrics, round_dir / "wm_calibration_metrics.json")

        # Stage 4: Generate candidates + apply gate + replay
        print(f"  [R{round_id}] Stage 4: Planning, gating, replay...")
        gate_records, replay_records = self._planning_gate_replay_stage(
            round_id, train_records, wm_model, wm_tokenizer, env, wm_train_result,
        )
        if gate_records:
            write_jsonl(gate_records, str(round_dir / "gate_records.jsonl"))
        if replay_records:
            write_jsonl(replay_records, str(round_dir / "replay_results.jsonl"))
            self._write_wm_replay_transitions(round_dir, replay_records)

        # Stage 5: Build verified policy SFT data
        print(f"  [R{round_id}] Stage 5: Build verified SFT data...")
        tool_schemas = env.tool_schemas if hasattr(env, "tool_schemas") else {}
        goal_conditions_map = {}
        for t in train_tasks:
            gc = _get_goal_conditions(t.get("intent", ""))
            if gc:
                goal_conditions_map[t["task_id"]] = gc
        sft_result = build_sft_data(
            train_records,
            use_verified_corrections=self.features.get("use_verified_corrections", True),
            use_world_model=use_world_model and wm_model is not None,
            world_model=wm_model,
            world_model_tokenizer=wm_tokenizer,
            env=env,
            tool_schemas=tool_schemas,
            sop_rules_path=self.config.get("sop_rules_path"),
            goal_conditions_map=goal_conditions_map,
        )
        sft_records = sft_result["sft_records"]
        write_jsonl(sft_records, str(round_dir / "policy_sft.jsonl"))

        # Stage 6: Train policy
        policy_training_seconds = 0.0
        train_result = None
        if sft_records:
            print(f"  [R{round_id}] Stage 6: Train policy...")
            from training.run_customer_sft import train_policy_sft
            sft_train, sft_val = _split_sft_train_val(sft_records, val_ratio=0.1)
            policy_train_start = time.time()
            policy_cfg = self.config.get("policy", {})
            train_result = train_policy_sft(
                model=model, tokenizer=tokenizer,
                train_records=sft_train, val_records=sft_val,
                output_dir=str(round_dir / "policy_lora"),
                learning_rate=policy_cfg.get("learning_rate", 1e-4),
                epochs=policy_cfg.get("epochs", 2),
                batch_size=policy_cfg.get("batch_size", 4),
                seed=self.config.get("experiment", {}).get("seed", 42),
            )
            policy_training_seconds = time.time() - policy_train_start

        # Stage 7: Evaluate on validation
        print(f"  [R{round_id}] Stage 7: Evaluate...")
        val_metrics = _evaluate(model, tokenizer, env, val_tasks, self.config, output_dir=round_dir / "eval")
        write_json(val_metrics, round_dir / "validation_metrics.json")

        # Stage 8: Save checkpoint
        _save_round_checkpoint(
            self.output_dir, round_id,
            policy_model=model, policy_tokenizer=tokenizer,
            wm_model=wm_model, wm_tokenizer=wm_tokenizer,
            wm_train_result=wm_train_result,
            round_metrics=val_metrics, config=self.config,
        )

        # Aggregate round metrics
        success_count = val_metrics.get("success_count", 0)
        round_metrics = {
            "round_id": round_id,
            "policy_metrics": val_metrics,
            "sft_data_stats": {
                "total": len(sft_records),
                "success": sft_result.get("num_success", 0),
                "correction": sft_result.get("num_correction", 0),
            },
            "cost_metrics": compute_cost_metrics(
                num_trajectories=len(train_tasks),
                wm_training_seconds=wm_training_seconds,
                policy_training_seconds=policy_training_seconds,
                successful_tasks=success_count,
            ),
            "gate_metrics": compute_gate_metrics(gate_records),
            "replay_metrics": compute_replay_metrics(replay_records),
            "features": self.features,
            "round_duration_seconds": time.time() - round_start,
        }

        state = RoundState(
            round_id=round_id,
            completed=True,
            completed_stages=["rollout", "wm_train", "planning", "sft_build", "policy_train", "eval", "checkpoint"],
        )
        self.save_round_state(round_id, state)

        return round_metrics

    def _wm_train_kwargs(self, round_id: int) -> dict[str, Any]:
        wm_cfg = self.config.get("world_model", {})
        return {
            "ema_momentum": wm_cfg.get("ema_momentum", 0.99),
            "distill_weight": wm_cfg.get("distill_weight", 0.0),
            "learning_rate": wm_cfg.get("learning_rate", 2e-5),
            "epochs": wm_cfg.get("epochs_per_round", wm_cfg.get("epochs", 1)),
            "batch_size": wm_cfg.get("batch_size", 4),
            "seed": self.config.get("experiment", {}).get("seed", 42),
        }

    def _planning_gate_replay_stage(
        self,
        round_id: int,
        train_records: list[dict],
        wm_model,
        wm_tokenizer,
        env,
        wm_train_result,
    ) -> tuple[list[dict], list[dict]]:
        gate_records: list[dict] = []
        replay_records: list[dict] = []

        use_planning = self.features.get("use_multi_candidate", False) and wm_model is not None
        use_gate = self.features.get("use_disagreement_gate", False) and wm_model is not None

        if not use_planning and not use_gate:
            return gate_records, replay_records

        from customer_service.planning.candidate_generator import CandidateGenerator
        from world_model.disagreement import predict_student_and_ema, apply_confidence_gate, compute_disagreement
        from world_model.ema import LoRAEMATeacher

        planning_cfg = self.config.get("planning", {})
        gate_cfg = self.config.get("uncertainty_gate", {})
        high_risk_tools = self.config.get("replay", {}).get("high_risk_tools", ["cancel_order", "issue_refund"])

        generator = CandidateGenerator(
            num_candidates=planning_cfg.get("num_candidates", 4),
            temperature=planning_cfg.get("temperature", 0.7),
            top_p=planning_cfg.get("top_p", 0.9),
        )

        ema_teacher = None
        if use_gate and wm_train_result is not None:
            ema_ckpt = Path(wm_train_result.get("output_dir", "")) / "ema_teacher_lora.pt"
            if ema_ckpt.exists() and hasattr(wm_model, "base_model"):
                try:
                    ema_teacher = LoRAEMATeacher.from_checkpoint(
                        wm_model, str(ema_ckpt), device=next(wm_model.parameters()).device,
                    )
                except Exception:
                    pass

        tool_schemas = env.tool_schemas if hasattr(env, "tool_schemas") else {}

        for record in train_records:
            action = record.get("agent_action", {})
            if not action:
                continue

            state = {
                "goal": record.get("goal", ""),
                "dialogue_history": record.get("dialogue_history", []),
                "visible_business_state": record.get("agent_visible_business_state") or record.get("business_state_before", {}),
                "belief_state": record.get("belief_state_before", {}),
                "available_tools": tool_schemas,
            }

            if not use_gate:
                continue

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
                from customer_service.replay.snapshot import ReplaySnapshot
                from customer_service.replay.counterfactual_replay import compare_actions_from_same_snapshot

                snapshot_path = self.output_dir / f"round_{round_id}" / "replay_snapshots" / f"{record['snapshot_id']}.json"
                if not snapshot_path.exists():
                    continue

                snapshot = ReplaySnapshot.from_json(snapshot_path.read_text(encoding="utf-8"))
                correction_action = None
                if use_planning:
                    candidates = generator.generate(wm_model, wm_tokenizer, state, num_candidates=1)
                    for c in candidates:
                        if c.parse_valid and c.action:
                            correction_action = c.action
                            break

                if correction_action:
                    replay_result = compare_actions_from_same_snapshot(
                        snapshot=snapshot,
                        original_action=action,
                        correction_action=correction_action,
                        env=env,
                        user_simulator=None,
                        verifiers=None,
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
                    })
                    if replay_result.strictly_better:
                        record.setdefault("_replay_verified_correction", correction_action)
                        record.setdefault("_replay_result", {
                            "progress_gain": replay_result.progress_gain,
                            "reward_gain": replay_result.reward_gain,
                        })

        return gate_records, replay_records

    def _write_wm_replay_transitions(self, round_dir: Path, replay_records: list[dict]) -> None:
        wm_replay_records = []
        for rr in replay_records:
            for branch_key, source in [("original", "replay_original"), ("correction", "replay_correction")]:
                wm_replay_records.append({
                    "task_id": rr.get("task_id", ""),
                    "episode_id": rr.get("task_id", ""),
                    "step_id": rr.get("step_id", 0),
                    "transition_source": source,
                    "environment_verified": True,
                    "sample_weight": 1.0,
                    "agent_action": rr.get(branch_key + "_action", {}),
                })
        write_jsonl(wm_replay_records, str(round_dir / "wm_replay_transitions.jsonl"))

    def save_round_state(self, round_id: int, state: RoundState) -> None:
        self.round_states.append(state)
        state.save(self.output_dir / f"round_{round_id}" / "round_state.json")
