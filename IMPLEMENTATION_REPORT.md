# Implementation Report

## Completed Modules and Corresponding Commits

### P0: Fix Coevolution Blockers
- Fixed `build_sft_data` return value handling (dict, not list)
- Fixed `error_code_dist` undefined reference
- Strict train/validation/test split: val_tasks used for per-round evaluation, test_tasks only in final evaluation
- Fixed cross-round epoch with `epochs_per_round` config
- Fixed LoRA cross-round loading (no double-wrapping)
- Implemented `--dry-run` and `--resume-from-round` CLI
- Added `experiment_id` to output directory
- Fixed `trajectory_source` from "tau3_retail" to "mock_retail"

### P1: Complete State Snapshot
- `comap/customer_service/replay/snapshot.py` — ReplaySnapshot with deep-copy capture/restore, state hash
- `MockRetailUserSimulator.export_state()` / `import_state()` with full state including RNG and provided_info

### P2: Same-Origin Dual-Branch Counterfactual Replay
- `comap/customer_service/replay/counterfactual_replay.py` — ReplayBranchResult, CounterfactualReplayResult
- `compare_actions_from_same_snapshot()` with strict improvement validation
- High-risk tool enforcement, goal_conditions passing, side-effect checking

### P3: Multi-Candidate Action Generation
- `comap/customer_service/planning/candidate_generator.py` — ActionCandidate, CandidateGenerator
- Model-based multi-sequence generation, rule-based fallback, deduplication

### P4: EMA + Student-EMA Disagreement Gate
- `comap/world_model/disagreement.py` — WorldModelPrediction, DisagreementComponents, GateDecision
- `compute_disagreement()` with weighted components
- `apply_confidence_gate()` with low/high thresholds and high-risk tool override
- `predict_student_and_ema()` for dual prediction

### P5: Action Ranking and Selection
- `comap/customer_service/planning/action_ranker.py` — RankedCandidate, rank_candidates, select_best_action
- Scoring: success_prob + goal_progress - risk - disagreement - sop_risk
- Accept/replay/reject ordering, safe clarification fallback

### P6: Cross-Space Consistency Supervision
- `comap/world_model/cross_space_consistency.py` — 5 consistency rules
- `check_cross_space_consistency()` and `compute_consistency_loss()`

### P7: Strict WM vs Policy Data Separation
- build_sft_data already separates success/correction streams
- WM data includes all real transitions (success + failure)
- Policy SFT only includes verified success + replay-verified corrections

### P8: Coevolution Modular Refactor
- `comap/coevolution/round_state.py` — RoundState with task/config hashing

### P9: Unified Environment Interface
- `comap/customer_service/interfaces.py` — Updated Protocol with get_visible_state, get_full_state, evaluate_outcome
- `build_environment()` factory for mock_retail / tau3
- `MockRetailEnvironment.evaluate_outcome()` added

### P10: Ablation Configs and Metrics
- 8 config files in `comap/configs/customer_service/`
- All 7 experiment groups + ablation variants

## Core Interface and Data Flow Changes

1. `build_sft_data()` returns dict with `sft_records` and `error_code_distribution`
2. `trajectory_source` changed from "tau3_retail" to "mock_retail"
3. Per-round evaluation uses val_tasks; final test only once after all rounds
4. ReplaySnapshot enables capture/restore of complete environment state
5. CounterfactualReplayResult enforces same-origin dual-branch verification
6. Disagreement gate provides accept/replay/reject decisions
7. Cross-space consistency adds 5 invariant checks

## Test Results

```
374 passed in 4.32s
compileall: clean
```

## Incomplete Items

- P3 (official τ³-bench): Requires installing tau3-bench package; adapter skeleton exists
- Full e2e co-evolution with real model: Requires GPU + 8B model
- Brier Score, Calibration ECE: Not yet computed (need sufficient prediction samples)
- AUROC for disagreement predicting WM errors: Requires real WM predictions

## MockRetail Two-Round E2E Command

```bash
python -m training.run_co_evolution \
  --config comap/training/configs/mock_retail_full_coevolution_smoke.yaml \
  --policy-model-path <model_path>
```

## τ³ Official Experiment Command

```bash
# After installing tau3-bench
python -m training.run_co_evolution \
  --config comap/configs/customer_service/full_method.yaml \
  --policy-model-path <model_path>
```

## Ablation Commands

```bash
for cfg in comap/configs/customer_service/*.yaml; do
  python -m training.run_co_evolution --config $cfg --policy-model-path <model_path>
done
```

## Known Resource Requirements and Risks

- CPU-only smoke tests work; GPU required for real model training
- `torch.save(optimizer.state_dict())` may hang on Windows CPU for AdamW
- No actual 8B model tested end-to-end in CI
- Ablation results not yet generated (require real model)
