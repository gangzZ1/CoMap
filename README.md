# CoMAP: Co-Evolving World Models and Agent Policies for LLM Agents

<p align="center">
  <a href="https://arxiv.org/abs/2606.02372">
    <img src="https://img.shields.io/badge/arXiv-2606.02372-b31b1b.svg" alt="arXiv">
  </a>
  <a href="comap/LICENSE">
    <img src="https://img.shields.io/badge/License-Apache--2.0-green.svg" alt="License">
  </a>
</p>

<p align="center">
  <a href="https://loyiv.github.io/">Youwei Liu</a>,
  <a href="https://iwangjian.github.io/">Jian Wang†</a>,
  <a href="https://wanghanlinhenry.github.io/">Hanlin Wang</a>,
  <a href="https://www4.comp.polyu.edu.hk/~cswjli/">Wenjie Li</a>
</p>

## Overview

<p align="center">
  <img src="assets/figure1.png" width="85%">
</p>

**Figure 1. Conceptual illustration of CoMAP.**  
CoMAP co-evolves the world model and the agent policy in a closed loop. The world model provides lookahead states for policy improvement, while the agent policy generates on-policy interactions for world-model updating.

<p align="center">
  <img src="assets/fiugre2.png" width="95%">
</p>

**Figure 2. Framework overview.**  
At each step, the agent first drafts an action, the world model predicts its future state, and the policy performs future-aware reflection to refine the action. The resulting trajectories are used for on-policy self-distillation of the world model and policy-side evolution.

---

## Citation

If you find this work helpful, please consider citing:

```bibtex
@article{liu2026comap,
  title   = {Co-Evolving World Models and Agent Policies for LLM Agents},
  author  = {Liu, Youwei and Wang, Jian and Wang, Hanlin and Li, Wenjie},
  journal = {arXiv preprint arXiv:2606.02372},
  year    = {2026},
  url     = {https://arxiv.org/abs/2606.02372}
}
```

---

## 1. Customer Service Agent MVP — System Architecture

This repository extends CoMAP with a customer-service-agent MVP implementing a **Belief-Business Dual-Space World Model + EMA Self-Distillation + Verification-Enhanced SFT** co-evolution system.

```
Real Environment Sampling
→ Belief-Business Dual-Space Trajectories
→ Tool/SOP/Outcome Three-Tier Verification
→ Dual-Space World Model (Real State Supervision)
→ EMA World Model Self-Distillation
→ WM-Assisted Candidate Action Consequence Prediction
→ Environment Replay Verification of Corrections
→ Verification-Enhanced LoRA-SFT Policy Update
→ Multi-Round Co-Evolution
```

### Original CoMAP vs Customer Service Extension

The original CoMAP framework (ALFWorld/ETO/SDPO) is preserved under `comap/integrations/eto/`, `comap/integrations/sdpo/`, and `comap/orchestrator/`. The customer service extension adds new interfaces, environment adapters, verifiers, and training pipelines under `comap/customer_service/`, `comap/integrations/mock_retail/`, and `comap/world_model/` without modifying the original ALFWorld text parser or ETO/SDPO code.

### Mock Environment Disclaimer

**`MockRetailEnvironment` is NOT the official τ³-bench environment.** It is a simplified 5-tool, 30-task mock for unit testing and local closed-loop validation. It does not represent real customer service complexity. Official benchmark integration (P3) requires installing the `tau3-bench` package separately.

```
comap/
├── customer_service/          # Core business logic
│   ├── schemas.py             # Pydantic models (AgentAction, BeliefState, BusinessState, StepRecord)
│   ├── interfaces.py          # CustomerServiceEnvironment Protocol
│   ├── state_delta.py         # Business state diff
│   ├── belief_tracker.py      # Belief tracking + missing_slots + classify_user_act
│   ├── action_parser.py       # Structured action parsing + tool validation
│   ├── correction_builder.py  # Correction action construction (WM-assisted)
│   ├── reward.py              # Reward computation
│   ├── policy_metrics.py      # Extended policy evaluation metrics + cost tracking
│   └── verifiers/             # Three-tier verification (tool / SOP / outcome)
├── integrations/
│   ├── mock_retail/           # MockRetail environment (5 tools, 30 tasks) — NOT τ³
│   │   ├── environment.py     # MockRetailEnvironment
│   │   ├── user_simulator.py  # MockRetailUserSimulator
│   │   └── tasks.json         # Train(20) / Val(5) / Test(5) tasks
│   └── tau3/                  # Original τ³ adapter (preserved, not official integration)
├── world_model/
│   ├── customer_service_dataset.py   # WM dataset (visible state only, no future leak)
│   ├── customer_service_inference.py # WM inference + JSON decode + Pydantic validate
│   ├── structured_losses.py          # Causal-shift CE + honest unified loss + masked KL
│   ├── structured_metrics.py         # WM evaluation (6 categories)
│   └── ema.py                        # EMATeacher + LoRAEMATeacher
├── training/
│   ├── run_co_evolution.py           # Multi-round co-evolution main loop
│   ├── run_customer_sft.py           # Policy LoRA-SFT training
│   ├── run_customer_world_model.py   # WM training + evaluation
│   ├── run_customer_rollout.py       # Rule-based policy rollout
│   ├── compute_metrics.py            # Standalone metrics computation
│   ├── aggregate_metrics.py          # Cross-experiment metrics aggregation
│   └── configs/                      # Experiment configurations
│       ├── mock_retail_smoke.yaml
│       ├── mock_retail_wm_smoke.yaml
│       ├── mock_retail_wm_ema_smoke.yaml
│       ├── mock_retail_full_coevolution_smoke.yaml
│       ├── tau3_retail_wm_sft.yaml
│       └── experiments/              # 8 experiment configs (6 groups + 2 ablations)
├── scripts/                          # Shell entry points
└── common/                           # ProjectLayout, io_utils (read_json, write_json, read_jsonl, write_jsonl)
```

---

## 2. Official τ³ Environment

The official τ³ customer service benchmark is **not yet integrated** (P3 pending). When available:

- **Repository**: `https://github.com/salesforce/tau3-bench` (check for actual URL)
- **pip package**: `tau3-bench` (verify package name after installation)
- **Version/commit**: Record the exact commit SHA after installation
- **Python**: 3.10+ required by τ³
- **Environment variables**: Set per official τ³ documentation

The adapter layer (`comap/integrations/tau3/`) maps:
```
Official Task → CustomerTask
Official Tool Schema → ToolDefinition
AgentAction → Official tool call
Official DB/State → BusinessState
Official User Act → Belief/NextUserAct labels
Official termination → OutcomeVerificationResult
```

---

## 3. Test Command

```bash
# Install dependencies
pip install -r requirements.txt

# Run all tests (from repo root)
export PYTHONPATH=comap
python -m pytest tests/ -q

# Run specific phase tests
python -m pytest tests/customer_service/test_p1_fixes.py -q
python -m pytest tests/world_model/test_p4_inference.py -q
python -m pytest tests/customer_service/test_p7_coevolution.py -q

# Compile check
python -m compileall comap/ -q
```

---

## 4. Mock Smoke Test Command

```bash
# Single-round Verify-SFT smoke test (no GPU needed)
python -m training.run_co_evolution --config comap/training/configs/mock_retail_smoke.yaml

# WM-only smoke test (EMA off)
python -m training.run_co_evolution --config comap/training/configs/mock_retail_wm_smoke.yaml

# WM + EMA smoke test
python -m training.run_co_evolution --config comap/training/configs/mock_retail_wm_ema_smoke.yaml

# Full 2-round co-evolution smoke test
python -m training.run_co_evolution --config comap/training/configs/mock_retail_full_coevolution_smoke.yaml
```

---

## 5. Base / Verify-SFT Command

```bash
# Base rollout (no training)
bash comap/scripts/run_customer_rollout.sh --config comap/training/configs/experiments/base.yaml

# Verify-SFT (single round with corrections)
bash comap/scripts/run_customer_coevolution.sh --config comap/training/configs/experiments/verify_sft.yaml

# Success-only SFT
bash comap/scripts/run_customer_coevolution.sh --config comap/training/configs/experiments/sft.yaml
```

---

## 6. World Model Training Command

```bash
# WM training only (from rollout data)
bash comap/scripts/run_customer_wm_train.sh \
  --train-jsonl outputs/rollout.jsonl \
  --model-name-or-path <model_path> \
  --output-dir outputs/wm_checkpoint

# Or as part of co-evolution (WM trained automatically)
bash comap/scripts/run_customer_coevolution.sh --config comap/training/configs/mock_retail_wm_smoke.yaml
```

---

## 7. Full Co-Evolution Command

```bash
# Full multi-round co-evolution with WM + EMA + corrections
bash comap/scripts/run_customer_coevolution.sh \
  --config comap/training/configs/mock_retail_full_coevolution_smoke.yaml

# With explicit model path
python -m training.run_co_evolution \
  --config comap/training/configs/mock_retail_full_coevolution_smoke.yaml \
  --policy-model-name-or-path <model> \
  --world-model-name-or-path <model>

# Aggregate metrics after run
bash comap/scripts/run_aggregate_metrics.sh --output-dir outputs/coevolution_run
```

---

## 8. Checkpoint Recovery Command

```bash
# Resume co-evolution from round N checkpoint
python -m training.run_co_evolution \
  --config comap/training/configs/mock_retail_full_coevolution_smoke.yaml \
  --resume-from-checkpoint outputs/coevolution/round_2

# Resume world model training
python -m training.run_customer_world_model \
  --train-jsonl <path> \
  --model-name-or-path <model> \
  --output-dir outputs/wm_checkpoint \
  --resume-from-checkpoint outputs/wm_checkpoint

# Resume policy SFT
python -m training.run_customer_sft \
  --train-jsonl <path> \
  --model-name-or-path <model> \
  --output-dir outputs/policy_checkpoint \
  --resume-from-checkpoint outputs/policy_checkpoint
```

Each round saves: `round_N/{policy/, world_model_student/, world_model_ema_teacher*, metrics.json, config_snapshot.yaml}`

---

## 9. Demo Data vs Real Experiment Results

**Demo data** is generated by `examples/demo_visualization.py` with `trajectory_source: "synthetic_demo"`. It uses random data and MUST NOT be used for experimental conclusions.

**Real experiment results** are written to `outputs/experiments/<run_id>/` by `run_co_evolution.py`. They contain:
- Actual model outputs with `raw_model_output` and `parse_success` fields
- Verification results from Tool/SOP/Outcome verifiers
- Training metrics from real gradient updates
- Checkpoint files from actual LoRA training

To distinguish: check `trajectory_source` — real data has `rollout`, demo data has `synthetic_demo`.

---

## 10. Known Limitations

- **No GPU testing**: All smoke tests run on CPU (PyTorch 2.13.0+cpu)
- **`torch.save(optimizer.state_dict())` for AdamW hangs on Windows CPU**: WM checkpoint avoids saving optimizer state; production (GPU/Linux) may not be affected
- **No official τ³-bench integration (P3)**: Using `MockRetailEnvironment` instead
- **No SDFT/SDPO/PPO**: By design, first version scope
- **User simulator is rule-based**, not learned
- **`tool_arg_exact_match` and `tool_arg_slot_f1`** use tool execution success as proxy (not full argument matching)
- **No emotion/personality/trust** in belief state: Only verifiable fields (intent, slots, commitment, issues, next_user_act)
- **No multi-domain training**: Single retail domain only
- **No external LLM pseudo-labeling**: All training labels come from environment ground truth
- **WM predictions are not ground truth**: Never used to fix/replace actual state observations

---

## Six Experiment Groups

| Group | World Model | EMA | Corrections | Multi-Round |
|-------|:-----------:|:---:|:-----------:|:-----------:|
| Base | - | - | - | - |
| SFT | - | - | - (success only) | - |
| Verify-SFT | - | - | Yes | - |
| WM-Verify-SFT | Yes | - | Yes | - |
| WM-EMA-Verify-SFT | Yes | Yes | Yes | - |
| Full-CoEvolution | Yes | Yes | Yes | Yes |

+ 2 ablation configs: `ablation_wm_no_ema`, `ablation_wm_ema`

All components independently togglable via config `features` flags.

### Co-Evolution Loop

```python
for round_id in range(num_rounds):
    trajectories = rollout(policy, environment, train_tasks)
    world_model = train_world_model(trajectories)       # + EMA update
    sft_data = build_sft_data(trajectories, world_model) # WM-assisted corrections
    policy = train_policy_sft(sft_data)                  # LoRA-SFT
    evaluate_and_save(round_id, policy, world_model)
```

### Evaluation Metrics

**Policy:** JSON Valid Rate, Tool Name Accuracy, Tool Arg EM/Slot-F1, Invalid Tool Call Rate, SOP Violation Rate, Task Success Rate, Goal Progress, Avg Steps, Unnecessary Tool Calls

**World Model:** Tool Success Accuracy/F1, Business Delta EM, Business Field Macro-F1, Belief Field Macro-F1, Next User Act Accuracy, JSON Valid Rate, Forgetting

**Cost:** Trajectories/round, WM/Policy training hours, Inference tokens, Correction candidates & replay pass rate, Error code distribution

### Test Summary

286 tests covering:
- P0: Git & engineering cleanup
- P1: Data & training correctness (28 tests)
- P2: MockRetail single-round closed loop (25 tests)
- P4: Dual-space world model real supervision (35 tests)
- P5: EMA self-distillation (27 tests)
- P6: WM-assisted correction (6 tests)
- P7: Multi-round co-evolution (20 tests)
- P8: Extended metrics & cost tracking (19 tests)
- P10: Hardening & data leak audit (11 tests)
- + Schema, verifiers, belief tracker, reward, action parser, state delta, smoke tests

---

## Contact

For questions, please contact:

```text
loyiv5477@gmail.com
```
