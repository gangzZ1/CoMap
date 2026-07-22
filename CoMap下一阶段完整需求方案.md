# CoMap 下一阶段完整需求方案

## 0. 文档定位

本文档供 Code Agent 直接执行，用于将当前 CoMap 项目从“组件基本齐全、主流程未闭环”的状态，修改为可运行、可验证、可开展正式实验的系统。

本阶段必须始终围绕以下研究方案，不得改变核心定义：

> 面向状态化工具客服 Agent 的信念—业务双空间世界模型，通过 Student–EMA 预测分歧进行可信度门控，使用同起点反事实环境回放验证修正动作，并以真实状态转移和验证轨迹分别驱动世界模型与策略共同演化。

本阶段优先完成 MockRetail 最小闭环；在验收通过之前，不进行正式 8B 模型训练，也不宣称已经完成 τ³-bench 接入。

---

## 1. 当前代码基线

- 仓库：`https://github.com/gangzZ1/CoMap`
- 目标分支：`fix/integrate-verified-coevolution-pipeline`
- 审查基线提交：`0dab670`
- 当前主入口：`comap/training/run_co_evolution.py`
- 当前问题：候选规划、Student–EMA 门控和反事实回放主要发生在 rollout 之后，未决定环境真正执行的动作。

修改前先创建新分支，例如：

```bash
git switch fix/integrate-verified-coevolution-pipeline
git pull --ff-only
git switch -c fix/online-verified-planning-loop
```

不得直接在 `main` 上修改。

---

## 2. 本阶段最终目标

### 2.1 每个真实交互回合的正确执行顺序

每个客服回合必须严格执行：

1. 获取当前对话、可见业务状态和信念状态；
2. 保存环境、用户模拟器、信念、对话和随机状态快照；
3. 客服策略模型生成 K 个候选动作；
4. 对候选执行 JSON、工具参数、工具前置条件和 SOP 预检查；
5. Student 世界模型和 EMA Teacher 分别预测每个合法候选的后果；
6. 计算 Student–EMA 多字段分歧；
7. 低分歧且低风险候选可直接参与最终排序；
8. 中等分歧或高风险候选必须从同一快照执行反事实回放；
9. 高分歧候选拒绝，并在预算内重新生成；
10. 选择最终动作；若无候选通过，使用安全澄清或转人工动作；
11. 恢复最初快照，保证规划过程没有污染真实环境；
12. 在真实环境中只执行一次最终动作；
13. 记录真实业务状态转移、信念转移、用户下一行为和结果；
14. 真实转移进入世界模型数据；
15. 成功动作及回放验证严格更优的动作进入策略 SFT 数据。

### 2.2 目标闭环

```mermaid
flowchart TD
    A[当前对话与双空间状态] --> B[保存同起点快照]
    B --> C[Policy 生成 K 个动作]
    C --> D[规则预检查]
    D --> E[Student 与 EMA 预测]
    E --> F{可信度门控}
    F -->|低分歧| G[候选排序]
    F -->|需验证| H[同起点反事实回放]
    F -->|高分歧| I[重生成或安全兜底]
    H --> G
    I --> G
    G --> J[恢复初始快照]
    J --> K[真实执行最终动作]
    K --> L[真实状态监督 WM]
    K --> M[验证轨迹训练 Policy]
    L --> N[下一轮 Student 与 EMA]
    M --> O[下一轮客服策略]
```

---

## 3. 不在本阶段范围内的事项

以下内容暂不作为第一批修改目标：

- 不实现新的强化学习算法；
- 不引入 DPO、PPO、GRPO 替代验证增强 SFT；
- 不更换核心基础模型；
- 不提前运行大规模 8B 三轮实验；
- 不把本地 `Tau3EnvironmentAdapter` 宣称为官方 τ³-bench；
- 不允许用 LLM Judge 代替可程序化的工具、SOP、业务结果验证；
- 不允许仅增加测试文件但不接入真实主入口。

---

## 4. 总体工程原则

### 4.1 单一主入口

项目最终只能保留一套实际运行的共同演化主流程。

建议采用以下二选一方案，优先方案 A：

- 方案 A：让 `run_co_evolution.py` 调用 `CoEvolutionRunner`，并将阶段逻辑迁入模块化 Runner；
- 方案 B：暂时保留 `run_co_evolution.py` 为唯一入口，删除或明确弃用没有接入的 Runner。

禁止长期保留两套行为不一致的流程。

### 4.2 模型职责隔离

- Policy Model：生成客服候选动作；
- Student World Model：预测候选动作的环境后果；
- EMA Teacher：对 Student 参数做指数滑动平均，并提供稳定预测；
- Verifier：基于环境、工具 schema、SOP 和任务目标做确定性验证；
- User Simulator：生成用户下一行为；
- Environment：执行工具并提供真实业务状态。

禁止让 World Model 生成客服候选动作。

### 4.3 无验证不得进入修正 SFT

修正动作进入策略训练集必须同时满足：

```text
snapshot_restored == true
tool_valid == true
sop_valid == true
tool_execution_success == true（调用工具时）
no_new_severe_side_effect == true
goal_progress_correction >= goal_progress_original
strictly_better == true
```

缺失快照、回放失败、验证异常、字段缺失时必须拒绝样本，禁止默认为通过。

---

## 5. 工作包 WP1：统一配置和启动校验

### 5.1 修改目标

统一所有模块读取的功能开关，移除 `use_multi_candidate` 与 `use_planning` 混用。

统一配置：

```yaml
features:
  use_world_model: true
  use_ema_distillation: true
  use_planning: true
  use_disagreement_gate: true
  use_counterfactual_replay: true
  use_verified_corrections: true
  use_multi_round: true
```

`uncertainty_gate.enabled` 可以删除，或只作为上述开关的别名；不能再出现两个开关互相矛盾。

### 5.2 完整配置建议

```yaml
planning:
  num_candidates: 4
  temperature: 0.7
  top_p: 0.9
  max_regeneration_attempts: 2
  safe_fallback_strategy: clarify
  score_weights:
    success_probability: 1.0
    goal_progress: 0.8
    business_risk: 1.2
    disagreement: 0.8
    sop_risk: 1.5

uncertainty_gate:
  low_threshold: 0.15
  high_threshold: 0.35
  weights:
    tool: 0.20
    business: 0.30
    belief: 0.20
    next_user_act: 0.10
    goal_progress: 0.20

replay:
  min_reward_gain: 0.01
  min_progress_gain: 0.0
  require_strict_improvement: true
  high_risk_tools:
    - cancel_order
    - issue_refund

world_model:
  use_lora: true
  lora_rank: 16
  lora_alpha: 32
  lora_dropout: 0.05
  ema_momentum: 0.99
  distill_weight: 0.1
  distill_temperature: 2.0
  consistency_verification_weight: 0.2
```

### 5.3 启动前强校验

新增 `validate_coevolution_config(config)`：

- `use_ema_distillation=true` 时必须 `use_world_model=true`；
- `use_disagreement_gate=true` 时必须同时启用世界模型和 EMA；
- `use_counterfactual_replay=true` 时环境必须支持 `export_state/import_state`；
- `num_candidates >= 2`；
- `0 <= low_threshold < high_threshold <= 1`；
- 正式方法启用 EMA 时，世界模型必须使用 LoRA，除非显式允许全模型 EMA；
- 缺少模型路径时在加载模型前报出清晰错误。

### 5.4 涉及文件

- `comap/configs/customer_service/full_method.yaml`
- `comap/training/configs/mock_retail_full_coevolution_smoke.yaml`
- 所有消融配置；
- `comap/training/run_co_evolution.py`
- 可新增 `comap/coevolution/config_validation.py`

### 5.5 验收标准

- 全方法配置确实启用规划、门控和回放；
- 消融配置每次只关闭目标组件；
- 非法组合在模型加载前失败；
- 所有模块只读取统一字段。

---

## 6. 工作包 WP2：把验证规划器接入在线 Rollout

### 6.1 核心要求

在 `env.execute_tool(action)` 之前调用 `VerifiedActionPlanner.plan()`。

`rollout()` 需要新增参数或上下文：

```python
rollout(
    policy_model,
    policy_tokenizer,
    env,
    tasks,
    config,
    *,
    world_model=None,
    world_model_tokenizer=None,
    ema_teacher=None,
    planner=None,
    ...,
)
```

如果规划关闭，行为必须退化为原来的单动作生成。

### 6.2 Planner 输入

```python
PlanningContext(
    task_id,
    episode_id,
    step_id,
    goal,
    dialogue_history,
    visible_business_state,
    belief_state,
    available_tools,
    customer_id,
    goal_conditions,
)
```

### 6.3 Planner 输出

```python
PlanningResult(
    selected_action,
    selected_candidate_id,
    selection_source,
    candidates,
    ranked_candidates,
    replay_results,
    regeneration_count,
    snapshot_id,
    state_restored,
)
```

其中 `selection_source` 只能取：

- `single_action`；
- `low_disagreement_accept`；
- `replay_verified`；
- `regenerated_accept`；
- `safe_fallback`。

禁止把 `require_replay` 当作最终选择来源，因为它只是中间状态。

### 6.4 Rollout 伪代码

```python
snapshot = ReplaySnapshot.capture(...)
snapshot_path = save_snapshot(snapshot, snapshot_dir)

if planner_enabled:
    result = planner.plan(
        policy_model=policy_model,
        policy_tokenizer=policy_tokenizer,
        student_world_model=world_model,
        ema_teacher=ema_teacher,
        world_model_tokenizer=world_model_tokenizer,
        state=planning_context,
        snapshot=snapshot,
        env=env,
        user_simulator=customer,
        tool_verifier=tool_verifier,
        sop_verifier=sop_verifier,
        goal_conditions=goal_conditions,
    )
    action = parse_selected_action(result.selected_action)
    snapshot.restore(env, customer)
else:
    action = generate_single_action(...)

assert env_state_hash() == snapshot.state_hash_equivalent
tool_result = env.execute_tool(action)
```

规划完成后必须恢复快照，再执行最终动作；否则候选回放会污染真实轨迹。

### 6.5 StepRecord 新增/填充字段

- `candidate_actions`：每个候选的动作、预测、分歧、门控结果；
- `selected_candidate_id`；
- `selection_source`；
- `planning_trace`；
- `snapshot_id`；
- `snapshot_path`；
- `state_hash_before`；
- `executed_action_hash`；
- `planning_model_calls`；
- `replay_count`；
- `regeneration_count`。

### 6.6 验收标准

- `record.agent_action == PlanningResult.selected_action`；
- 高分歧且未通过回放的动作没有执行；
- 每个真实回合只执行一次最终动作；
- 关闭规划后与旧单动作路径行为一致。

---

## 7. 工作包 WP3：完善 Planner 状态机

### 7.1 候选生成

必须使用 Policy Model：

```python
generator.generate(policy_model, policy_tokenizer, context)
```

不得使用 World Model 生成候选。

候选不足 K 个时可以使用安全规则候选补齐，但需要标记 `source=rule_fallback`。

### 7.2 预检查

模型预测前过滤：

- JSON无法解析；
- 工具不存在；
- 必需参数缺失；
- 参数类型错误；
- 明确违反业务前置条件；
- 明确违反SOP。

预检查失败的候选不得调用世界模型，减少推理成本。

### 7.3 门控规则

- `D <= low_threshold` 且非高风险工具：`accept_prediction`；
- `low_threshold < D <= high_threshold`：`require_replay`；
- 高风险工具：无论分歧多低都 `require_replay`；
- `D > high_threshold`：`reject_or_regenerate`。

如果 EMA Teacher 缺失但配置要求门控，必须报错，禁止把所有候选默认为接受。

### 7.4 回放与选择

对 `require_replay` 候选：

1. 从同一快照执行候选；
2. 获取完整真实转移；
3. 与原始候选或当前最佳候选比较；
4. 只保留验证合法的候选；
5. 高风险动作必须证明严格改进；
6. 回放后恢复环境和用户模拟器；
7. 按验证结果优先、预测评分次优进行排序。

若没有通过候选：

- 在预算内重新生成；
- 达到最大次数后使用无工具的澄清动作；
- 对不可恢复或高风险异常使用转人工动作。

### 7.5 验收标准

- Planner不能返回 `require_replay` 未验证动作；
- `regeneration_count`真实变化；
- 无EMA时不会静默通过；
- Planner返回后环境状态与快照一致。

---

## 8. 工作包 WP4：修复反事实回放链路

### 8.1 快照加载

统一使用：

```python
snapshot = load_snapshot(record["snapshot_path"])
```

删除所有：

```python
ReplaySnapshot.from_json(...)
round_dir / "replay_snapshots" / f"{snapshot_id}.json"
```

### 8.2 分支隔离

每个候选回放前必须：

```python
snapshot.restore(env, user_simulator)
```

比较完成后再次恢复。需要记录：

- `state_hash_before_original`；
- `state_hash_before_correction`；
- `state_hash_after_original`；
- `state_hash_after_correction`；
- `state_hash_after_restore`。

前两个哈希必须相同，恢复后的哈希必须与原始快照一致。

### 8.3 完整回合回放

回放不能只执行工具，还必须包含：

- 工具结果；
- 业务状态after和delta；
- 用户下一回应；
- 信念状态更新；
- 任务进度；
- 终局成功；
- 副作用；
- 奖励。

当前回放中的 `belief_state_after` 只是复制before状态，需要接入与真实rollout一致的 `BeliefTracker.update()`。

### 8.4 验证结果定义

`CounterfactualReplayResult` 应至少保存：

```python
original: ReplayBranchResult
correction: ReplayBranchResult
correction_valid: bool
strictly_better: bool
progress_gain: float
reward_gain: float
risk_delta: float
rejection_reasons: list[str]
snapshot_restored: bool
```

### 8.5 验收标准

- 原始分支与修正分支严格同起点；
- 任一分支执行不会影响另一分支；
- 规划结束后不污染真实环境；
- 回放异常默认拒绝修正样本；
- 回放结果可完整转成世界模型训练记录。

---

## 9. 工作包 WP5：补齐双空间世界模型监督

### 9.1 世界模型输入

- 任务目标；
- 对话历史；
- Agent可见业务状态；
- 当前信念状态；
- 候选动作；
- 可用工具schema。

严禁向模型输入 Agent 在该时刻不可见的隐藏业务字段。

### 9.2 世界模型目标输出

统一训练与推理schema：

```json
{
  "tool_success": true,
  "business_delta": {},
  "belief_transition": {
    "intent": "query_order",
    "known_slots_added": {},
    "missing_slots": [],
    "commitment": "unknown",
    "unresolved_issues": []
  },
  "next_user_act": "provide_information",
  "goal_progress": 0.5,
  "terminal_success_probability": 0.0,
  "business_risk": 0.0
}
```

训练prompt、训练target、Pydantic schema、推理prompt必须一致。

### 9.3 真实标签构造

- `tool_success`：真实工具执行结果；
- `business_delta`：真实状态before/after计算；
- `belief_transition`：真实BeliefTracker更新结果；
- `next_user_act`：用户模拟器实际下一行为；
- `goal_progress`：OutcomeVerifier真实进度；
- `terminal_success_probability`：训练标签使用0/1终局结果；
- `business_risk`：由不可逆副作用、SOP违规和高风险工具失败构造的确定性标签。

### 9.4 样本来源

世界模型训练数据包括：

- 在线真实执行转移：权重1.0；
- 回放验证原始分支：可配置权重；
- 回放验证修正分支：可配置权重；
- 不允许只含动作、没有状态转移的伪回放样本。

### 9.5 一致性损失

修复参数名为：

```python
consistency_verification_weight
```

若当前阶段不能给出可微的一致性损失实现，则先设置为0并删除“已经启用”的表述；禁止配置为0.2但训练中完全不生效。

### 9.6 验收标准

- 训练target和推理schema字段完全一致；
- 每个字段都有明确真实标签来源；
- 缺少核心状态的回放记录无法进入WM Dataset；
- WM训练能够运行一个Tiny Model epoch而不报参数错误。

---

## 10. 工作包 WP6：稳健实现 LoRA EMA 自蒸馏

### 10.1 参数更新

只对世界模型LoRA可训练参数维护EMA：

```text
theta_ema = momentum * theta_ema + (1 - momentum) * theta_student
```

### 10.2 损失

```text
L_WM = L_hard + lambda_KD * L_KD
```

- `L_hard`：真实环境状态转移的token-level监督；
- `L_KD`：同一输入上Student与EMA Teacher输出分布的KL；
- EMA Teacher不参与反向传播。

### 10.3 安全切换EMA参数

为LoRA EMA实现上下文管理器，例如：

```python
with ema_teacher.use_ema_weights():
    ema_output = world_model(...)
```

必须使用 `try/finally` 恢复Student参数，防止推理异常后模型永久停留在EMA权重。

### 10.4 多轮续训

Round r+1必须加载：

- Round r Student LoRA；
- Round r EMA state；
- 优化器与scheduler（仅真正resume同一训练时）；
- global_step和epoch。

需要区分：

- `continue_training`：继续同一轮中断训练；
- `next_round_init`：用上一轮参数初始化新一轮，但重新建立本轮优化器。

### 10.5 验收标准

- EMA只保存LoRA参数；
- Student与EMA哈希不同但参数键一致；
- EMA推理异常后Student参数完整恢复；
- Round 1确实从Round 0适配器初始化，而非重新加载基础模型。

---

## 11. 工作包 WP7：严格构造验证增强 SFT 数据

### 11.1 正样本

成功episode中满足工具与SOP合法的每一步均可进入正样本，但需保留：

- episode_id；
- step_id；
- 原始上下文；
- 实际执行动作；
- 最终episode成功标记。

### 11.2 修正样本

修正样本必须来自 `replay_verified`，并携带：

- 原始失败动作；
- 修正动作；
- 原始错误码；
- snapshot_id；
- progress_gain；
- reward_gain；
- risk_delta；
- correction_valid；
- strictly_better；
- verification_source=`same_origin_counterfactual_replay`。

删除如下危险逻辑：

```python
if env is not None and no_snapshot_id:
    correction_verified = True
```

缺少快照必须拒绝，而不是自动通过。

### 11.3 数据切分

- 按task_id或episode_id分组；
- 同一任务不得跨train/validation/test；
- 回放分支必须继承原任务split；
- 测试集轨迹不得用于WM、Policy或阈值调优。

### 11.4 Policy训练

确保传入：

- `gradient_accumulation_steps`；
- `success_sample_weight`；
- `correction_sample_weight`；
- LoRA配置；
- 训练前后adapter hash。

### 11.5 验收标准

- 无回放严格改进标记的修正样本数为0；
- 失败的回放不会进入SFT；
- 训练验证测试无episode泄漏；
- 梯度累积参数真实生效。

---

## 12. 工作包 WP8：统一共同演化 Runner

### 12.1 每轮阶段

建议正式Runner顺序：

```text
Stage 0  加载上一轮Policy/Student/EMA
Stage 1  在线验证规划Rollout
Stage 2  构造真实WM数据与回放WM数据
Stage 3  训练Student WM并更新EMA
Stage 4  构造验证增强Policy SFT数据
Stage 5  LoRA-SFT更新Policy
Stage 6  固定验证集评估
Stage 7  保存全部检查点、配置、指标和RoundState
```

注意：Round 0可使用初始化世界模型。如果世界模型尚未训练，必须明确采用以下一种策略：

- Warm-start：先用离线真实轨迹预训练WM，再进行Round 0规划；推荐。
- Bootstrap：Round 0关闭WM门控，只采集真实轨迹；Round 1起启用门控。

禁止使用未训练世界模型的随机分歧直接控制高风险动作。

### 12.2 Resume语义

`resume_from_round=N` 必须：

- 检查Round N-1完整完成；
- 验证配置快照或记录差异；
- 加载历史round metrics；
- 不重复基础模型评估，除非显式指定；
- 从N继续写入，不能覆盖已完成轮次。

### 12.3 检查点目录建议

```text
round_0/
  round_state.json
  config_snapshot.yaml
  train_rollout/
  replay_results.jsonl
  gate_records.jsonl
  wm_train.jsonl
  world_model_student/
  world_model_ema/
  policy_sft_train.jsonl
  policy_sft_val.jsonl
  policy_adapter/
  validation_metrics.json
```

### 12.4 验收标准

- 只有一套Runner被CLI调用；
- 两轮smoke test可以完整运行；
- 第二轮加载第一轮模型；
- 中断后可从指定轮恢复；
- 每轮产物完整且互不覆盖。

---

## 13. 工作包 WP9：指标与日志

### 13.1 主要效果指标

- Task Success Rate；
- Tool Name Accuracy；
- Tool Argument Exact Match / Slot F1；
- Invalid Tool Call Rate；
- SOP Violation Rate；
- Goal Progress；
- Average Turns；
- Irreversible Side-effect Rate。

### 13.2 世界模型指标

- Tool Success Accuracy / Brier Score；
- Business Delta Exact Match / Field F1；
- Belief Transition Slot F1；
- Next User Act Accuracy；
- Goal Progress MAE；
- Terminal Success Brier Score；
- Business Risk AUROC/F1。

### 13.3 门控与回放指标

- 平均Student–EMA分歧；
- accept/replay/reject比例；
- 高置信错误率；
- 分歧检测错误AUROC；
- replay触发率；
- replay通过率；
- strict improvement rate；
- 平均progress/reward gain；
- 因副作用被拒绝比例。

### 13.4 成本指标

- 每任务Policy调用次数；
- 每任务WM调用次数；
- 平均候选数；
- 平均回放次数；
- replay额外时延；
- 推理token数；
- 每成功任务成本。

所有指标必须从真实记录计算，禁止用缺失字段默认值产生看似正常的0。

---

## 14. 工作包 WP10：测试要求

### 14.1 单元测试

- 配置组合校验；
- 快照保存、加载、恢复；
- RNG恢复；
- Student与EMA分歧；
- 高风险工具强制回放；
- 候选预检查；
- 回放严格改进判断；
- LoRA EMA保存加载；
- episode级数据切分。

### 14.2 关键集成测试

必须新增真正的 `test_gate_changes_executed_action.py`：

1. 构造候选A和B；
2. A被门控拒绝，B被接受或回放通过；
3. 运行真实rollout一步；
4. 断言环境只执行B；
5. 断言record中的agent_action为B；
6. 断言A没有产生真实业务副作用。

必须新增 `test_online_replay_restores_state.py`：

1. 保存快照；
2. 回放多个候选；
3. 断言每个候选起点哈希一致；
4. 断言Planner返回后环境与用户模拟器恢复；
5. 真实执行最终动作后状态只包含最终动作影响。

### 14.3 两轮端到端Smoke Test

不能只调用两次独立rollout。测试必须覆盖：

```text
Round 0 rollout
→ WM train
→ EMA checkpoint
→ verified SFT
→ Policy train
→ validation
→ Round 1加载Round 0
→ Round 1完整运行
```

断言：

- 两轮均有真实轨迹；
- gate_records非空；
- 至少人为构造一个replay触发；
- replay_results非空；
- WM训练数据字段完整；
- Policy adapter发生更新；
- Student与EMA状态均保存；
- Round 1加载日志和哈希证明继承Round 0。

### 14.4 CI

GitHub Actions需覆盖新分支或通过PR触发。至少运行：

```bash
python -m compileall -q comap tests
ruff check comap tests --select E,F,W --ignore E501
PYTHONPATH=comap pytest tests -q -m "not slow"
```

禁止在测试失败时使用宽泛 `try/except: pass` 跳过关键功能。

---

## 15. 工作包 WP11：τ³-bench 接入条件

只有 WP1–WP10 全部验收后，才进行官方τ³接入。

### 15.1 必须使用官方对象

- 官方任务加载器；
- 官方零售领域环境；
- 官方工具执行接口；
- 官方用户模拟器或规定交互协议；
- 官方任务成功评价器；
- 官方split。

### 15.2 环境快照方案

优先级：

1. 官方环境原生export/import；
2. 深拷贝可序列化状态；
3. 初始任务状态＋动作事件日志＋随机种子的确定性重放。

必须通过“同一快照执行同一动作得到相同结果”的确定性测试。

### 15.3 官方评估隔离

- validation用于阈值和配置；
- test只在最终模型上运行；
- 禁止用test回放轨迹训练；
- 报告官方指标和本项目扩展指标；
- 与榜单对照时必须使用相同模型、工具设置和评估协议，否则只能作为参考，不能宣称直接超越。

---

## 16. 推荐实施顺序和提交拆分

### Commit 1：配置和运行时阻断错误

- 统一feature flags；
- 修复 `consistency_verification_weight`；
- 开启WM LoRA；
- 修复策略gradient accumulation；
- 加入配置校验。

### Commit 2：快照和反事实回放修复

- 使用真实snapshot_path；
- 删除不存在的from_json；
- 补齐用户与信念转移；
- 加入状态哈希隔离断言。

### Commit 3：在线Verified Planner

- Planner完成候选、门控、回放、重生成、兜底状态机；
- Policy生成候选；
- EMA缺失时fail fast。

### Commit 4：Planner接入Rollout

- 在工具执行前规划；
- 执行最终动作；
- 记录planning trace；
- 删除事后重复规划代码。

### Commit 5：WM标签与回放数据

- 统一训练/推理schema；
- 补齐progress/success/risk标签；
- 写入完整回放转移。

### Commit 6：严格验证SFT

- 修正样本强制回放验证；
- 删除无快照自动通过；
- 完成分组切分和样本权重。

### Commit 7：Runner与多轮续训

- 单一主入口；
- RoundState与resume；
- Student/EMA/Policy跨轮加载。

### Commit 8：端到端测试与CI

- 真正的动作执行变化测试；
- 两轮完整smoke；
- CI运行并修复全部失败。

每个提交只处理一个主题，禁止一次提交混入大量无关格式化。

---

## 17. 完成定义 Definition of Done

只有以下条件全部满足，才能认为本阶段完成：

- [ ] 主入口只有一套实际共同演化流程；
- [ ] Full Method配置真实启用规划、EMA门控和回放；
- [ ] 每个回合在工具执行前完成候选规划；
- [ ] 高风险动作未经回放不会真实执行；
- [ ] Planner完成后环境恢复到同一起点；
- [ ] 最终选择动作与真实执行动作完全一致；
- [ ] 世界模型训练目标与推理schema一致；
- [ ] 世界模型使用真实业务和信念转移监督；
- [ ] LoRA EMA能够训练、保存、加载和跨轮继承；
- [ ] 修正SFT样本全部有严格回放验证证据；
- [ ] 回放轨迹能作为完整WM训练样本；
- [ ] Round 1确实继承Round 0模型；
- [ ] 两轮MockRetail端到端测试通过；
- [ ] 所有非slow测试通过；
- [ ] 输出门控、回放、效果和成本指标；
- [ ] README提供可复现实验命令和输出说明。

---

## 18. Code Agent 最终交付物

Code Agent完成后必须提供：

1. 修改文件清单；
2. 每个工作包的实现说明；
3. 关键调用链说明；
4. 配置迁移说明；
5. 所有测试命令及完整结果；
6. 两轮smoke输出目录；
7. Round 0/1的Policy与WM适配器哈希；
8. 一条被门控改变真实执行动作的可复核轨迹；
9. 一条通过同起点回放进入SFT的修正轨迹；
10. 尚未完成或被明确推迟的事项，不得隐藏。

最终报告必须明确回答：

```text
1. 环境最终执行的动作是否由门控与回放决定？
2. 两个回放分支是否严格来自同一状态？
3. 未验证修正动作能否进入SFT？
4. Round 1是否真正继承Round 0的Policy、Student和EMA？
5. 当前是否已经连接官方τ³-bench？
```

若前四个问题不能提供代码、测试和产物证据，则不得将任务标记为完成。
