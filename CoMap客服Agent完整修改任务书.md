# CoMap 客服 Agent 完整修改任务书

> 用途：本文件可直接交给 Code Agent，作为 `gangzZ1/CoMap` 仓库的实施规范、任务清单与验收标准。
>
> 基线分支：`fix/customer-mvp`  
> 审阅基线提交：`4d51eb96b99bc06b1494cd0f74a7f52e3c5ed8ae`  
> 禁止直接覆盖 `main`；全部验收通过后再发起合并。

## 1. 研究目标与不可偏离的设计

实现以下完整方法：

> 面向状态化工具客服 Agent 的信念—业务双空间世界模型，通过 Student–EMA 预测分歧进行可信度门控，使用同起点反事实环境回放验证修正动作，并以真实状态转移和验证轨迹分别驱动世界模型与策略共同演化。

核心数据流：

```mermaid
flowchart TD
    A["对话、信念和业务状态"] --> B["策略生成 K 个候选动作"]
    B --> C["Student/EMA 预测候选后果"]
    C --> D["收益、风险及分歧评分"]
    D --> E{"可信度门控"}
    E -- 可信 --> F["选择动作并执行"]
    E -- 不可信 --> G["生成修正候选"]
    G --> H["同起点双分支回放"]
    H --> I{"修正严格更优？"}
    I -- 是 --> F
    I -- 否 --> B
    F --> J["获得真实状态转移"]
    J --> K["全部真实转移训练世界模型"]
    J --> L["验证动作构建策略 SFT"]
    K --> M["更新 Student 与 EMA"]
    L --> N["更新客服策略"]
```

必须遵循：

1. 世界模型可以学习成功、失败、工具报错和 SOP 违规产生的真实转移。
2. 策略模型只能学习最终成功轨迹中的有效动作，以及同起点回放验证通过的修正动作。
3. EMA 不仅用于知识蒸馏，还必须参与推理，与 Student 的预测分歧共同决定是否回放、拒绝或重新生成动作。
4. 修正动作不能只通过规则或世界模型验证，必须在可回滚环境中从错误动作发生前的同一状态执行。
5. 测试集只能在模型、阈值和配置全部冻结后运行一次。
6. 环境隐藏状态和回放快照不得进入模型 Prompt。
7. MockRetail 用于开发和单元测试；正式实验通过统一接口接入 τ³-bench。

## 2. 当前基线的已知阻断问题

修改前先确认并记录以下问题：

1. `build_sft_data()` 返回字典，但 `run_co_evolution()` 将其当作列表迭代。
2. `error_code_dist` 在共同演化主循环中未定义。
3. `val_tasks` 已加载但基本未使用，每轮反复使用 `test_tasks`。
4. `dry_run` 和 `resume_from_round` 参数没有真正控制主流程。
5. 世界模型恢复后使用 `range(start_epoch, epochs)`，后续轮可能不再训练。
6. LoRA 世界模型存在对 PEFT 模型重复包装的风险。
7. 当前回放保存的是调用回放函数时的环境状态，不是轨迹步骤的动作前状态。
8. 当前回放只执行修正动作，没有从同一起点重新执行原动作并比较。
9. 主流程没有向回放传递 `goal_conditions`，任务结果验证通常不会执行。
10. 当前 EMA 只参与蒸馏，未参与候选预测和分歧门控。
11. 当前每步只生成一个动作，没有候选集合和世界模型规划。
12. Mock 数据被标记为 `tau3_retail`，数据来源标识不准确。

## 3. 实施方式与提交纪律

- 在 `fix/customer-mvp` 上创建新的工作分支，例如 `feat/verified-dual-space-coevolution`。
- 保留用户已有改动，不进行无关格式化或大规模重写。
- 每个阶段单独提交，提交信息见第 15 节。
- 每阶段先补失败测试，再修改实现，最后运行全量非 GPU 测试。
- 所有配置开关必须有默认值，旧配置应尽量保持兼容。
- 真实模型依赖不得阻止 CI；为端到端测试提供 Fake Model、Fake Tokenizer 或规则策略。

---

## 4. P0：修复共同演化主流程

### 4.1 修复 SFT 返回值

文件：`comap/training/run_co_evolution.py`

将：

```python
sft_records = build_sft_data(...)
```

修改为：

```python
sft_result = build_sft_data(...)
sft_records = sft_result["sft_records"]
error_code_dist = sft_result["error_code_distribution"]
```

后续 `write_jsonl()` 和 `train_policy_sft()` 只能接收 `sft_records`。

### 4.2 严格划分 train/validation/test

- `train_tasks`：采集训练轨迹、训练 WM、构建策略 SFT。
- `val_tasks`：每轮评估、门控阈值校准、最佳 checkpoint 选择。
- `test_tasks`：所有设置冻结后进行一次最终评估。

禁止每轮在测试集上评估并据此修改实验。

### 4.3 修复跨轮 epoch

配置改为：

```yaml
world_model:
  epochs_per_round: 1
```

恢复时使用：

```python
end_epoch = start_epoch + epochs_per_round
for epoch in range(start_epoch, end_epoch):
    ...
```

### 4.4 修复 LoRA 跨轮加载

第一轮：

```python
base_model = AutoModelForCausalLM.from_pretrained(...)
model = get_peft_model(base_model, lora_config)
```

后续轮：

```python
base_model = AutoModelForCausalLM.from_pretrained(...)
model = PeftModel.from_pretrained(
    base_model,
    previous_adapter_path,
    is_trainable=True,
)
```

禁止先创建新 PEFT 模型，再对其调用 `PeftModel.from_pretrained()`。

### 4.5 修复 CLI

`run_co_evolution()` 增加 `resume_from_round`，并真正实现：

- `--dry-run`：检查配置、数据、依赖和目录，不加载大模型、不训练。
- `--resume-from-round N`：恢复上一轮策略、Student、EMA、优化器及轮次状态。
- 已完成轮次不得被静默覆盖。
- 输出目录必须包含 `experiment_id`，不能固定为同一个目录。

### P0 验收

- 完整入口能用 Fake Model 跑完一轮。
- `build_sft_data` 不再发生类型错误。
- 第二轮的 WM 参数确实继续变化。
- 每轮只评估 validation；final test 只执行一次。

---

## 5. P1：完整状态快照

新增：`comap/customer_service/replay/snapshot.py`

```python
@dataclass
class ReplaySnapshot:
    task_id: str
    episode_id: str
    step_id: int
    environment_state: dict[str, Any]
    user_simulator_state: dict[str, Any]
    belief_state: dict[str, Any]
    dialogue_history: list[dict[str, str]]
    rng_state: dict[str, Any]
    state_hash: str
```

要求：

- 所有字段深拷贝。
- `state_hash` 由规范化后的完整可回放状态计算。
- `MockRetailUserSimulator` 增加 `export_state()` 和 `import_state()`。
- 保存用户阶段、是否结束、耐心/重试次数、已提供槽位和随机状态。
- rollout 必须在生成和执行动作前保存快照。
- 轨迹只保存 `snapshot_id` 和 `state_hash_before`；完整快照单独存储。
- 世界模型和策略 Prompt 只能接收 agent 可见业务状态，不能接收快照中的隐藏字段。

建议目录：

```text
round_N/replay_snapshots/{snapshot_id}.json
```

### P1 验收

- `capture -> mutate -> restore` 后状态哈希完全一致。
- 用户模拟器、业务数据库、信念、对话和随机状态均可恢复。
- 隐藏业务字段不会出现在 Prompt 或公开 SFT 数据中。

---

## 6. P2：同起点双分支反事实回放

新增：`comap/customer_service/replay/counterfactual_replay.py`

定义：

```python
@dataclass
class ReplayBranchResult:
    action: dict[str, Any]
    tool_result: dict[str, Any]
    business_state_before: dict[str, Any]
    business_state_after: dict[str, Any]
    business_delta: dict[str, Any]
    belief_state_after: dict[str, Any]
    next_user_act: str | None
    tool_verification: dict[str, Any]
    sop_verification: dict[str, Any]
    outcome_verification: dict[str, Any]
    goal_progress: float
    side_effects: list[str]
    reward: float
    state_hash_after: str

@dataclass
class CounterfactualReplayResult:
    original: ReplayBranchResult
    correction: ReplayBranchResult
    correction_valid: bool
    strictly_better: bool
    progress_gain: float
    reward_gain: float
    risk_delta: float
    rejection_reasons: list[str]
```

核心接口：

```python
def compare_actions_from_same_snapshot(
    snapshot,
    original_action,
    correction_action,
    env,
    user_simulator,
    verifiers,
) -> CounterfactualReplayResult:
    ...
```

执行顺序必须严格为：

```python
restore(snapshot)
original_result = execute_complete_turn(original_action)

restore(snapshot)
correction_result = execute_complete_turn(correction_action)

restore(snapshot)
return compare(original_result, correction_result)
```

两个分支必须具有相同的 `state_hash_before`。

修正动作至少满足：

```python
tool_verification.passed
and sop_verification.passed
and tool_execution_success
and no_new_severe_side_effect
and correction_goal_progress >= original_goal_progress
and correction_reward > original_reward
```

支持配置：

```yaml
replay:
  min_reward_gain: 0.01
  min_progress_gain: 0.0
  require_strict_improvement: true
  high_risk_tools:
    - cancel_order
    - issue_refund
```

主流程必须传递任务 `goal_conditions`。高风险或不可逆动作始终强制真实回放。

### P2 验收

- 原分支不会污染修正分支。
- 只合法但没有改善结果的修正动作被拒绝。
- 工具/SOP 合法但任务结果更差的动作被拒绝。
- 通过回放的样本含原分支、修正分支和增益证据。

---

## 7. P3：多候选动作生成

新增：`comap/customer_service/planning/candidate_generator.py`

```python
@dataclass
class ActionCandidate:
    candidate_id: str
    action: dict[str, Any]
    generation_score: float | None
    parse_valid: bool
    source: str
```

接口：

```python
class CandidateGenerator:
    def generate(
        self,
        policy_model,
        tokenizer,
        context,
        num_candidates: int,
    ) -> list[ActionCandidate]:
        ...
```

要求：

- 使用 `num_return_sequences=K` 或等价的多次采样。
- 每个候选独立解析并去重。
- 过滤无效 JSON 和未知工具。
- 不足 K 个时允许规则修正器补充。
- 保存候选来源和平均 token log probability（能够取得时）。

```yaml
planning:
  num_candidates: 4
  temperature: 0.7
  top_p: 0.9
  max_regeneration_attempts: 2
```

---

## 8. P4：EMA 重构及 Student–EMA 分歧门控

### 8.1 EMA 只维护 LoRA 参数

修改：`comap/world_model/ema.py`

不要 `deepcopy(peft_model.base_model)`。维护 LoRA 参数字典：

```python
ema_state = {
    name: param.detach().clone()
    for name, param in model.named_parameters()
    if "lora_A" in name or "lora_B" in name
}
```

更新：

```python
ema_state[name].mul_(momentum).add_(
    student_param.data,
    alpha=1.0 - momentum,
)
```

推荐在同一个基础模型中维护 `student_adapter` 和 `ema_adapter`，推理时显式切换，避免复制 8B 主干。

### 8.2 双预测接口

新增：`comap/world_model/disagreement.py`

```python
def predict_student_and_ema(
    world_model,
    state,
    candidate_action,
) -> tuple[WorldModelPrediction, WorldModelPrediction]:
    ...
```

世界模型结构化输出至少包含：

```json
{
  "tool_success_probability": 0.82,
  "business_state_delta": {},
  "belief_transition": {},
  "next_user_act": "confirm",
  "goal_progress": 0.60,
  "terminal_success_probability": 0.30,
  "business_risk": 0.08
}
```

### 8.3 结构化分歧

实现：

```python
tool_disagreement = abs(student.tool_success_probability - ema.tool_success_probability)
business_disagreement = field_mismatch_rate(student.business_state_delta, ema.business_state_delta)
belief_disagreement = field_mismatch_rate(student.belief_transition, ema.belief_transition)
next_act_disagreement = float(student.next_user_act != ema.next_user_act)
goal_disagreement = abs(student.goal_progress - ema.goal_progress)
```

总分歧：

```text
U = wt*Utool + wb*Ubusiness + wu*Ubelief + wn*Unext + wg*Ugoal
```

```yaml
uncertainty_gate:
  enabled: true
  weights:
    tool: 0.20
    business: 0.30
    belief: 0.20
    next_user_act: 0.10
    goal_progress: 0.20
  low_threshold: 0.15
  high_threshold: 0.35
```

阈值只能在 validation 上校准。

### 8.4 门控行为

```python
if disagreement <= low_threshold:
    decision = "accept_prediction"
elif disagreement <= high_threshold:
    decision = "require_replay"
else:
    decision = "reject_or_regenerate"
```

高风险工具无论分歧高低，均设置为 `require_replay`。

每个候选必须记录：

```json
{
  "student_prediction": {},
  "ema_prediction": {},
  "disagreement_components": {},
  "total_disagreement": 0.27,
  "gate_decision": "require_replay"
}
```

### P4 验收

- EMA 参数不参与梯度。
- 优化器更新后 EMA 才更新。
- Student 与 EMA 可以针对同一候选产生独立结构化预测。
- 人为制造高分歧时会触发回放或拒绝。
- 高风险工具始终触发回放。

---

## 9. P5：候选评分与选择

新增：`comap/customer_service/planning/action_ranker.py`

评分：

```text
Score(a) =
  ws * predicted_success
  + wp * predicted_goal_progress
  - wr * business_risk
  - wu * student_ema_disagreement
  - wv * sop_risk
```

```yaml
planning:
  score_weights:
    success_probability: 1.0
    goal_progress: 0.8
    business_risk: 1.2
    disagreement: 0.8
    sop_risk: 1.5
```

选择顺序：

1. 删除 JSON 无效候选。
2. 删除工具和 SOP 明确违法候选。
3. 使用 Student/EMA 后果预测计算评分和分歧。
4. 低分歧、低风险候选可以执行。
5. 中等分歧或高风险候选必须回放。
6. 高分歧候选拒绝或重新生成。
7. 全部失败后生成安全澄清动作或转人工，禁止盲目执行。

---

## 10. P6：完善信念—业务双空间世界模型

修改：

```text
comap/customer_service/schemas.py
comap/world_model/customer_service_dataset.py
comap/world_model/customer_service_inference.py
comap/world_model/structured_losses.py
```

扩展预测目标：

- `tool_success_probability`
- `business_state_delta`
- `belief_transition`
- `next_user_act`
- `goal_progress`
- `terminal_success_probability`
- `business_risk`

新增：`comap/world_model/cross_space_consistency.py`

至少加入以下一致性约束：

- 业务状态身份已验证时，信念不能继续标记“缺少身份验证”。
- 已退款时，未解决问题中不应仍是“等待退款”。
- 已知 `order_id` 时，不应无条件预测用户再次提供订单号。
- 预测取消成功时，业务变化必须与 `cancelled` 一致。
- 工具预测失败时，不应产生该工具对应的成功业务转移。

总损失：

```text
Lwm = Lhard + λkd*Lkd + λconsistency*Lconsistency
```

```yaml
world_model:
  distill_weight: 0.1
  consistency_weight: 0.2
```

---

## 11. P7：严格拆分世界模型与策略数据

### 11.1 世界模型数据

所有经过真实环境执行的转移均可使用：

- 原策略成功动作；
- 原策略失败动作；
- 工具错误；
- SOP 违规；
- 回放原动作；
- 回放修正动作。

增加字段：

```python
transition_source: str
environment_verified: bool
sample_weight: float
```

未经真实环境执行的数据不得作为硬状态标签。

### 11.2 策略 SFT 数据

仅使用：

1. 最终成功 episode 中工具/SOP 验证通过且对任务有效的所有动作；
2. 同起点回放证明严格更优的修正动作。

不要只收集成功 episode 的最后一步。先按 `episode_id` 聚合，再根据最终结果筛选整条轨迹中的有效动作。

修正样本增加：

```python
sample_type: "correction"
verification_source: "same_origin_replay"
original_action: dict
correction_action: dict
progress_gain: float
reward_gain: float
replay_snapshot_id: str
```

SFT 的 train/validation 必须按 `episode_id` 分组划分，禁止简单取前 10%。

---

## 12. P8：重构共同演化阶段

建议目录：

```text
comap/coevolution/
├── runner.py
├── round_state.py
├── rollout_stage.py
├── world_model_stage.py
├── planning_stage.py
├── replay_stage.py
├── policy_stage.py
└── evaluation_stage.py
```

每轮顺序：

```python
trajectories = rollout_training_tasks()
wm_dataset = build_wm_dataset(all_real_transitions=trajectories)
student_wm, ema_wm = train_world_model(wm_dataset)
candidates = generate_action_candidates()
gated_candidates = apply_student_ema_gate(candidates)
replay_results = replay_uncertain_or_corrected_actions(gated_candidates)
sft_dataset = build_verified_policy_dataset(trajectories, replay_results)
policy = train_policy_sft(sft_dataset)
validation_metrics = evaluate_on_validation()
save_round_checkpoint()
```

每轮保存：

```text
round_N/
├── policy/
├── world_model_student/
├── world_model_ema/
├── optimizer/
├── replay_snapshots/
├── replay_results.jsonl
├── gate_records.jsonl
├── wm_train.jsonl
├── policy_sft.jsonl
├── validation_metrics.json
├── config_snapshot.yaml
└── round_state.json
```

---

## 13. P9：统一环境接口及 τ³ 接入

修改：`comap/customer_service/interfaces.py`

```python
class CustomerServiceEnvironment(Protocol):
    def reset(self, task): ...
    def execute_tool(self, action): ...
    def get_visible_state(self): ...
    def get_full_state(self): ...
    def export_state(self): ...
    def import_state(self, snapshot): ...
    def evaluate_outcome(self, task): ...
```

分别实现：

- `MockRetailEnvironment`
- `Tau3EnvironmentAdapter`

主流程使用工厂：

```python
env = build_environment(config["environment"])
```

配置：

```yaml
environment:
  type: mock_retail
```

或：

```yaml
environment:
  type: tau3
  domain: retail
```

Mock 数据统一标记为 `mock_retail`，不得继续伪装为 `tau3_retail`。

---

## 14. P10：实验配置、指标和测试

### 14.1 消融配置

创建：

```text
comap/configs/customer_service/
├── baseline_policy.yaml
├── verification_sft.yaml
├── dual_space_wm.yaml
├── dual_space_wm_ema.yaml
├── full_method.yaml
├── ablation_no_belief.yaml
├── ablation_no_ema.yaml
├── ablation_no_gate.yaml
├── ablation_no_replay.yaml
└── ablation_no_verification_sft.yaml
```

| 实验 | 双空间 WM | EMA | 分歧门控 | 同起点回放 | 验证 SFT |
|---|---:|---:|---:|---:|---:|
| Base | × | × | × | × | × |
| Verification-SFT | × | × | × | ✓ | ✓ |
| Dual-WM | ✓ | × | × | × | × |
| Dual-WM+EMA | ✓ | ✓ | × | × | × |
| No-Gate | ✓ | ✓ | × | ✓ | ✓ |
| No-Replay | ✓ | ✓ | ✓ | × | ✓ |
| Full | ✓ | ✓ | ✓ | ✓ | ✓ |

### 14.2 指标

策略指标：

- Task Success Rate
- Tool Name Accuracy
- Tool Argument Accuracy
- Invalid Tool Call Rate
- SOP Violation Rate
- 平均交互轮数
- 转人工率
- 不可逆副作用率

世界模型指标：

- Tool Success Accuracy/F1
- Business Delta Field-F1
- Belief Transition Field-F1
- Next User Act Accuracy
- Goal Progress MAE
- Terminal Success Brier Score
- JSON Valid Rate

门控指标：

- Student–EMA 平均分歧
- Gate Coverage/Reject Rate
- 高置信错误率
- AUROC：分歧预测世界模型错误
- Expected Calibration Error
- Replay Trigger Rate

回放指标：

- Correction Candidate Count
- Replay Pass Rate
- Strict Improvement Rate
- Average Progress/Reward Gain
- Side-effect Rejection Rate

成本指标：

- 每轮轨迹数
- WM/策略训练时间
- 每任务模型调用数及 token 数
- 每成功任务成本
- 回放额外开销

### 14.3 必须新增的测试

```text
tests/replay/test_snapshot_roundtrip.py
tests/replay/test_same_origin_replay.py
tests/replay/test_original_correction_isolation.py
tests/world_model/test_student_ema_disagreement.py
tests/world_model/test_confidence_gate.py
tests/world_model/test_cross_space_consistency.py
tests/planning/test_candidate_generation.py
tests/planning/test_action_ranking.py
tests/training/test_verified_sft_filter.py
tests/training/test_episode_level_success_collection.py
tests/training/test_multiround_wm_resume.py
tests/training/test_coevolution_e2e.py
tests/data/test_train_val_test_isolation.py
```

关键断言：

1. 两个回放分支的起始状态哈希相同。
2. 原动作分支不会污染修正动作分支。
3. 回放失败的修正动作不会进入 SFT。
4. 高分歧动作会触发回放或拒绝。
5. 失败真实转移可以进入 WM 数据。
6. 失败动作不能直接进入策略 SFT。
7. 成功 episode 的有效中间动作能够进入 SFT。
8. 第二轮 WM 和策略参数继续变化。
9. train/validation/test 的 task 与 episode 均无交叉。
10. 完整入口能用 Fake Model 跑完至少两轮。

---

## 15. 推荐提交顺序

```text
commit 1: fix coevolution blockers and dataset split usage
commit 2: add complete replay snapshot abstraction
commit 3: implement same-origin dual-branch replay
commit 4: add multi-candidate policy generation
commit 5: refactor LoRA EMA teacher
commit 6: implement Student-EMA disagreement gate
commit 7: add cross-space consistency supervision
commit 8: separate WM and verified policy datasets
commit 9: refactor multi-round coevolution runner
commit 10: add tau3 environment abstraction
commit 11: add ablation configs and metrics
commit 12: add end-to-end CI and documentation
```

每次提交说明中列出：

- 修改文件；
- 行为变化；
- 新增测试；
- 测试结果；
- 剩余风险。

## 16. 最终验收清单

- [ ] 完整 `run_co_evolution` 能执行。
- [ ] 两轮 Fake Model 端到端 CI 通过。
- [ ] 第二轮从第一轮策略和 WM 继续训练。
- [ ] EMA 只维护必要参数且不接收梯度。
- [ ] Student 和 EMA 都参与候选后果预测。
- [ ] 分歧值实际影响动作选择。
- [ ] 每个需回放步骤都有动作前完整快照。
- [ ] 原动作和修正动作从完全相同状态执行。
- [ ] 只有严格更优的修正动作进入 SFT。
- [ ] 全部真实转移可以进入 WM 训练数据。
- [ ] 未验证动作不能进入策略 SFT。
- [ ] 成功 episode 的有效中间步骤可以进入 SFT。
- [ ] train/validation/test 严格隔离。
- [ ] MockRetail 端到端测试通过。
- [ ] τ³ 通过统一环境接口接入。
- [ ] 全部消融可由配置开关运行。
- [ ] 指标能够按轮次和随机种子汇总均值、标准差。
- [ ] 合并 `main` 前 CI 全部通过。

## 17. Code Agent 最终交付格式

完成后必须提交一份 `IMPLEMENTATION_REPORT.md`，包括：

1. 已完成模块和对应提交；
2. 核心接口和数据流变化；
3. 全部测试命令和实际结果；
4. 未完成项及原因；
5. MockRetail 两轮端到端运行命令；
6. τ³ 正式实验运行命令；
7. 各消融配置运行命令；
8. 已知资源需求和风险；
9. 不得把未运行的实验写成已完成。

## 18. 实施优先级

严格按以下顺序执行：

1. 修复端到端阻断错误和数据集划分；
2. 实现完整快照及同起点双分支回放；
3. 重构 EMA 并实现 Student–EMA 分歧门控；
4. 实现多候选生成、评分和规划；
5. 完善双空间一致性监督及数据双流；
6. 跑通多轮 MockRetail；
7. 接入 τ³；
8. 运行消融和正式实验。

在核心流程通过前，不优先开发界面、图表或扩充大量 Mock 任务。
