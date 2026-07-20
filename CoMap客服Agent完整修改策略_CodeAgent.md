# CoMap 客服 Agent 完整修改策略（供 Code Agent 执行）

## 0. 任务背景与当前基线

目标仓库：`https://github.com/gangzZ1/CoMap`

审查基线提交：

```text
b027882d6509ac7ca07ec5a90864f4968d55afc1
```

最终目标：在保留原始 CoMAP/ALFWorld/ETO/SDPO 实现的前提下，完成一个面向工具增强客服 Agent 的研究系统：

```text
真实/基准客服环境采样
→ 信念—业务双空间轨迹
→ 工具/SOP/结果三级验证
→ 双空间世界模型真实状态监督
→ EMA 世界模型自蒸馏
→ 世界模型辅助候选动作后果预测
→ 环境回放验证修正动作
→ 验证增强 LoRA-SFT 更新策略
→ 多轮共同演化
```

当前仓库已经有 Schema、简化环境、验证器、规则修正器、EMA 类、世界模型/SFT 训练脚本和实验配置，但存在关键正确性问题，且共同演化入口尚未真正串联。

本方案必须分阶段执行。每一阶段通过测试和验收后才能进入下一阶段，禁止一次性实现全部功能。

---

## 1. 总体原则

1. 保留原始 `comap/integrations/eto`、`comap/integrations/sdpo`、`comap/orchestrator` 和 ALFWorld 代码。
2. 客服逻辑通过新接口和适配器实现，不在 ALFWorld 文本动作解析器中增加条件分支。
3. `MockRetailEnvironment` 仅用于单元测试和本地闭环；正式实验必须使用官方客服基准环境。
4. 工具成功、SOP合规和任务完成必须由确定性环境/规则验证，不能由 LLM 自我判断。
5. 世界模型输出是预测，不是真值；修正动作必须在原状态回放验证。
6. 第一版策略优化使用 LoRA-SFT，不引入 PPO、SDPO 或 SDFT。
7. 真实状态监督始终是世界模型主损失，EMA蒸馏只能作为稳定项。
8. 所有模型输入和输出必须留存可审计日志，特别检查未来信息泄漏。
9. 所有实验必须区分训练集、验证集和固定测试集。
10. 随机 Demo 数据不得作为论文实验结果。

---

## 2. 目标架构

```text
comap/
├── customer_service/
│   ├── schemas.py
│   ├── interfaces.py
│   ├── action_parser.py
│   ├── belief_tracker.py
│   ├── state_delta.py
│   ├── correction_builder.py
│   ├── reward.py
│   └── verifiers/
│       ├── tool_verifier.py
│       ├── sop_verifier.py
│       └── outcome_verifier.py
├── integrations/
│   ├── mock_retail/
│   │   ├── environment.py
│   │   ├── user_simulator.py
│   │   └── tasks.json
│   └── tau3/
│       ├── environment_adapter.py
│       ├── task_loader.py
│       ├── action_mapper.py
│       ├── state_mapper.py
│       └── trajectory_exporter.py
├── world_model/
│   ├── customer_service_dataset.py
│   ├── customer_service_inference.py
│   ├── structured_losses.py
│   ├── structured_metrics.py
│   └── ema.py
├── training/
│   ├── run_customer_rollout.py
│   ├── run_customer_sft.py
│   ├── run_customer_world_model.py
│   ├── run_co_evolution.py
│   ├── compute_metrics.py
│   └── configs/
│       ├── mock_retail_smoke.yaml
│       └── tau3_retail_wm_sft.yaml
└── scripts/
    ├── run_customer_rollout.sh
    ├── run_customer_policy_sft.sh
    ├── run_customer_wm_train.sh
    └── run_customer_coevolution.sh
```

如官方基准仍使用 `tau2-bench` 包名，代码模块可保留 `tau3` 作为研究命名，但 README 必须明确实际依赖的包名、版本和提交 SHA。

---

## 3. 阶段 P0：Git 与工程清理

### 3.1 建立开发分支

```bash
git checkout -b fix/customer-mvp
```

禁止在本阶段重写 Git 历史或强制推送。

### 3.2 新增 `.gitignore`

至少包含：

```gitignore
__pycache__/
*.py[cod]
.pytest_cache/
.mypy_cache/
.ruff_cache/
.env
.env.*
outputs/
checkpoints/
wandb/
*.pt
*.pth
*.safetensors
```

不要直接删除已提交文件后重写历史；只在正常提交中移除缓存文件。

### 3.3 区分 Demo 与真实结果

- 将随机数据生成器保留在 `examples/demo_visualization.py` 或明确命名的 Demo 目录。
- `trajectory_source` 必须为 `synthetic_demo`。
- README 标明 Demo 图不能用于实验结论。
- 正式结果写入 `outputs/experiments/<run_id>/`，不得提交大模型权重。

### 3.4 验收

- 工作树不再跟踪 `__pycache__` 和 `.pyc`。
- 原始 CoMAP 模块无功能改动。
- `python -m compileall` 通过。

---

## 4. 阶段 P1：修复数据与训练正确性

这是最高优先级阶段。未完成前不得开始正式模型训练。

### 4.1 修复 SFT 修正样本 Target

文件：`comap/training/run_customer_sft.py`

当前错误：修正样本同时存在 `agent_action` 和 `correction_action` 时，代码优先选择原错误动作。

改为：

```python
sample_type = record.get("sample_type")
if sample_type == "correction":
    target_action = record.get("correction_action")
else:
    target_action = record.get("agent_action")

if not target_action:
    return None
```

测试：

- 成功样本目标等于 `agent_action`。
- 修正样本目标等于 `correction_action`。
- 缺失目标的样本被拒绝并记录计数。

### 4.2 实现真正逐样本加权损失

不能先取 Batch 标量损失再乘权重。实现：

```text
token CE(reduction=none)
→ 按 labels != -100 mask
→ 每个样本分别求平均
→ 乘 success/correction weight
→ Batch 平均
```

新增纯函数：

```python
weighted_causal_lm_loss(logits, labels, sample_weights)
```

必须对 logits/labels 做因果移位。

### 4.3 修复梯度累积尾批次

世界模型和策略模型训练脚本都需要处理：当 Batch 数不能整除 `gradient_accumulation_steps` 时，最后累积的梯度也要执行 `optimizer.step()`。

推荐按 `step_idx == len(loader)-1` 判断尾批次。

### 4.4 修复世界模型硬监督错位

文件：`comap/world_model/structured_losses.py`

因果 LM 交叉熵必须：

```python
shift_logits = logits[..., :-1, :].contiguous()
shift_labels = labels[..., 1:].contiguous()
```

然后再计算 CE。

### 4.5 修复“伪结构化损失”

短期可选两种方式，优先使用方案 A。

#### 方案 A：先诚实使用统一 JSON 损失

```text
L_hard = causal_json_ce
L_total = L_hard + lambda_kd * L_kd
```

删除或停止记录虚假的 `loss_business/loss_belief/loss_next_act`。

#### 方案 B：实现字段 Token Mask

在数据编码时记录：

```python
business_mask
belief_mask
next_act_mask
```

分别计算：

```text
L_hard = λe Le + λb Lb + λa La
```

只有实现真实字段 Mask 后才能在论文中声称使用分项损失。

### 4.6 正确保存信念状态 before/after

rollout 每一步必须：

```python
belief_before = belief.model_dump()
belief = belief_tracker.update(...)
belief_after = belief.model_dump()
```

禁止：

```python
belief_state_before = dialogue_history[-2]
belief_state_before = {}
```

### 4.7 修复缺失槽位计算

`BeliefTracker.compute_missing_slots()`必须根据当前意图对应的工具和SOP计算，而不是遍历后 `pass`。

建立显式映射：

```python
INTENT_TO_TOOL = {
    "query_order": "query_order",
    "cancel_order": "cancel_order",
    "return_order": "check_return_eligibility",
}
```

将工具必填参数、SOP前置字段中可由用户提供的槽位加入 `missing_slots`。业务布尔状态如 `identity_verified` 不应伪装成用户字符串槽位，应单独记录为 `required_business_preconditions` 或未解决步骤。

### 4.8 实现下一用户行为标签

新增确定性 `UserActMapper`：

```text
provide_order_id
provide_customer_id
provide_email
accept_solution
reject_solution
ask_refund_timeline
ask_next_step
end_dialogue
unknown
```

训练标签来自真实下一轮用户回复或基准环境用户动作；不得来自世界模型自己的预测。

### 4.9 修复 JSON 合法率统计

必须在解析前保存：

```python
raw_model_output
parse_success
parse_error
```

JSON合法率以原始输出为分母。不能在解析失败后替换为合法 fallback，再把 fallback 统计为合法JSON。

### 4.10 修复布尔条件优先级

所有类似表达式必须加括号：

```python
elif use_verified_corrections and (
    tool_failed or sop_failed
):
```

### 4.11 验收

- 新增的全部单元测试通过。
- 修正样本不再训练原错误动作。
- 世界模型 CE 与 Hugging Face `labels=`损失在同输入上数值接近。
- `belief_state_before`和`belief_state_after`均通过 Schema。
- JSON合法率能够识别原始非法输出。

---

## 5. 阶段 P2：完善 MockRetail 单轮真实闭环

本阶段暂时不接官方τ³、不训练世界模型，目标是跑通真实 `Verify-SFT`。

### 5.1 重命名简化环境

当前手写的 `Tau3EnvironmentAdapter`应移动/重命名为：

```text
MockRetailEnvironment
```

避免对外声称已经接入官方τ³。

### 5.2 定义统一环境接口

文件：`comap/customer_service/interfaces.py`

```python
class CustomerServiceEnvironment(Protocol):
    def reset(self, task: CustomerTask) -> EnvironmentObservation: ...
    def step(self, action: AgentAction) -> EnvironmentStep: ...
    def export_state(self) -> dict: ...
    def import_state(self, state: dict) -> None: ...
    def get_visible_business_state(self) -> BusinessState: ...
    def get_full_business_state(self) -> BusinessState: ...
```

策略只能读取 `visible_business_state`。

### 5.3 完整环境快照

快照至少保存：

```json
{
  "db": {},
  "task_id": "",
  "goal": {},
  "step_count": 0,
  "finished": false,
  "user_simulator_state": {},
  "dialogue_history": []
}
```

每一步动作执行前，将 `environment_state_before`或稳定 `snapshot_id`写入轨迹。

### 5.4 结果验证器作为成功真值

为每个任务定义结构化目标条件。成功判定：

```python
outcome = outcome_verifier.verify(...)
success = outcome.task_success
```

`user_satisfied`单独记录，不得代替任务成功。

### 5.5 修正动作回放

流程：

```text
恢复原动作前快照
→ 执行 correction_action
→ 工具验证
→ SOP验证
→ 结果进度验证
→ 与原动作结果比较
```

只有满足以下条件才保留：

```text
工具合法
AND SOP合法
AND 无严重副作用
AND goal_progress >= 原动作
```

最好要求 `goal_progress`严格提高，纯询问信息动作除外。

### 5.6 建立固定任务集

至少30个Mock任务，按任务ID固定划分：

```text
train 20
validation 5
test 5
```

不得把同一任务的不同轨迹拆到不同Split。

### 5.7 实现真实单轮 Verify-SFT

`run_co_evolution.py`第一版实际执行：

```text
加载基础策略
→ train任务rollout
→ 验证与修正回放
→ 构建SFT数据
→ LoRA-SFT
→ 保存checkpoint
→ 重新加载checkpoint
→ 固定test任务评测
```

### 5.8 修复脚本

- 新增实际存在的 `training.run_customer_rollout`。
- Shell脚本不得调用不存在的 `integrations.tau3.run_rollout`。
- 删除未被 argparse 接收的 `--round-id`，或在Python入口正确实现。
- 所有路径由配置或命令行传入，不硬编码本机盘符。

### 5.9 验收

- Base与Verify-SFT使用相同测试任务。
- 训练产生真实LoRA checkpoint，重新加载成功。
- 模型训练前后至少一个LoRA参数变化。
- 指标来自原始模型输出，不使用人工 `error_rate`。
- 输出完整轨迹、训练数据统计、checkpoint和评测结果。

---

## 6. 阶段 P3：接入官方τ³客服环境

### 6.1 固定依赖版本

在 README/lockfile记录：

```text
官方仓库URL
pip包名
版本号或commit SHA
Python版本
必要环境变量
```

不要根据“τ³”名称猜API；以安装后的官方实际接口为准。

### 6.2 仅实现适配层

官方环境对象不能直接传播到训练代码。适配器负责：

```text
官方Task → CustomerTask
官方Tool Schema → ToolDefinition
AgentAction → 官方工具调用
官方DB/状态 → BusinessState
官方User Act → Belief/NextUserAct标签
官方终局判定 → OutcomeVerificationResult
```

### 6.3 数据可见性

明确区分：

```text
environment_hidden_state
agent_visible_state
training_label_state
```

策略输入不得包含未来工具结果、真实用户隐藏目标或不可见数据库字段。

### 6.4 快照能力

优先使用官方环境原生clone/reset/replay机制；如无原生快照：

- 记录任务种子和完整动作历史；
- 通过reset后重放恢复到动作前状态；
- 验证重放后的状态哈希与原状态一致。

### 6.5 验收

- 官方Retail领域至少三类任务可运行。
- 官方工具结果和数据库状态映射正确。
- 同一任务重放状态一致。
- 官方成功判定与本地OutcomeVerifier一致或差异有记录。
- Mock与官方环境共用同一策略、轨迹和验证接口。

---

## 7. 阶段 P4：双空间世界模型真实监督

### 7.1 状态定义

业务状态：

```text
e_t = 当前真实业务事实（训练标签可见、策略按权限可见）
```

信念状态：

```text
b_t = intent + known_slots + missing_slots + commitment
      + unresolved_issues + next_user_act
```

第一版不加入情绪、人格、信任程度等不可验证心理字段。

### 7.2 转移训练样本

输入：

```text
goal + dialogue_history_until_t
+ visible_business_state_t
+ belief_state_t
+ candidate_action_t
+ tool_schema
```

标签：

```json
{
  "tool_success": true,
  "business_delta": {},
  "belief_transition": {},
  "next_user_act": ""
}
```

注意：Prompt不能包含`tool_result_t`、`business_state_after`或下一用户回复。它们只用于Target。

### 7.3 训练与验证

先关闭蒸馏：

```yaml
use_ema_distillation: false
distill_weight: 0.0
```

先证明学生世界模型可以学习真实状态转移。

### 7.4 世界模型推理

新增 `customer_service_inference.py`：

- deterministic JSON decoding；
- Pydantic解析；
- 解析失败记录；
- 可选重试一次；
- 禁止用真实下一状态修复预测。

### 7.5 指标

必须报告：

```text
JSON Valid Rate
Tool Success Accuracy/F1
Business Delta Exact Match
Business Field Macro-F1
Belief Field Macro-F1
Next User Act Accuracy
```

### 7.6 验收

- 独立测试集指标可计算。
- 世界模型输出真实来自模型生成，不是复制标签。
- 去除未来信息后仍能推理。
- 训练和测试任务ID无重叠。

---

## 8. 阶段 P5：EMA 世界模型自蒸馏

### 8.1 正确教师更新

```text
phi = momentum * phi + (1-momentum) * theta
```

教师：

- `eval()`；
- `requires_grad=False`；
- 不进入optimizer；
- 更新参数和必要floating buffers；
- 不更新整数buffer。

### 8.2 LoRA内存策略

第一版优先：

```text
共享同一冻结基础模型
＋学生LoRA适配器
＋EMA教师LoRA适配器
```

避免 `deepcopy` 整个8B模型导致显存翻倍。若暂时使用全模型deepcopy，只允许在小模型单元测试中使用。

### 8.3 蒸馏目标

真实标签位置做：

```text
L_WM = L_real_CE + λKD * KL(P_teacher || P_student)
```

不要把它称为SDFT reverse-KL；这里是CoMAP式EMA稳定蒸馏。

### 8.4 跨轮保存

每轮保存：

```text
world_model/student_adapter/
world_model/ema_teacher_adapter/
optimizer.pt
scheduler.pt
trainer_state.json
metrics.json
```

下一轮必须加载上一轮学生和EMA教师，而不是重新从基础模型初始化教师。

### 8.5 消融

```text
WM-NoEMA
WM-EMA
```

比较准确率、跨轮遗忘和训练波动。

---

## 9. 阶段 P6：世界模型辅助验证修正

### 9.1 候选动作后果预测

策略生成候选动作后：

```python
wm_prediction = world_model.predict(
    history,
    visible_business_state,
    belief_state,
    candidate_action,
)
```

预测包括：

```text
工具是否成功
业务状态变化
信念状态变化
下一用户行为
```

### 9.2 错误归因

```text
WM预测错误、真实动作合法 → 更新世界模型
WM预测正确、动作违规/失败 → 更新策略
业务预测对、信念预测错 → 信念侧样本
工具合法但结果未完成 → 策略规划样本
```

### 9.3 修正器

第一版允许规则修正器与模型修正器并存：

```text
规则修正器：处理明确Schema/SOP错误
模型修正器：处理策略和多步规划错误
```

模型修正输入：

```text
原动作 + WM预测 + 验证错误码 + 当前状态
```

模型输出仍必须通过同一环境回放验证。

### 9.4 安全门控

世界模型不能直接批准高风险工具。执行条件：

```text
JSON合法
AND 工具Schema通过
AND SOP通过
AND 必要前置业务状态通过
```

### 9.5 验收

- `wm_prediction`真实写入每条相关轨迹。
- `WM-Verify-SFT`与`Verify-SFT`区别来自世界模型，而不是人工错误率。
- 所有修正样本包含原动作、预测、验证反馈、修正动作和回放结果。

---

## 10. 阶段 P7：真正的多轮共同演化

### 10.1 主循环

```python
for round_id in range(num_rounds):
    train_rollouts = rollout(policy, train_tasks)
    wm_data = build_world_model_data(train_rollouts)
    world_model, ema_teacher = train_world_model(...)
    corrections = build_verified_corrections(...)
    policy = train_policy_sft(...)
    val_metrics = evaluate(policy, world_model, val_tasks)
    test_metrics = evaluate(policy, world_model, fixed_test_tasks)
    save_round_state(...)
```

### 10.2 Round状态

```json
{
  "round_id": 1,
  "policy_checkpoint": "...",
  "world_model_checkpoint": "...",
  "ema_teacher_checkpoint": "...",
  "train_task_ids_hash": "...",
  "test_task_ids_hash": "...",
  "config_hash": "...",
  "random_seed": 42,
  "completed_stages": []
}
```

支持中断恢复，不能重复将同一轮数据追加两次。

### 10.3 固定测试集

每轮测试集完全相同。测试轨迹不得进入：

- 世界模型训练；
- SFT数据；
- 修正数据；
- 示例检索库。

### 10.4 防止错误自增强

- 修正动作必须验证；
- 保留一定比例人工/规则成功锚点；
- 每轮记录错误类型变化；
- 若验证集退化超过阈值，不推广新checkpoint。

### 10.5 验收

- 至少2轮真实训练完成。
- Round N策略产生新轨迹，Round N+1使用这些轨迹更新。
- checkpoint链条可追溯。
- 重新运行相同seed可近似复现。

---

## 11. 正式实验矩阵

| 实验 | WM | EMA | 验证修正 | 多轮 |
|---|---:|---:|---:|---:|
| Base | 否 | 否 | 否 | 否 |
| Success-SFT | 否 | 否 | 否 | 否 |
| Verify-SFT | 否 | 否 | 是 | 否 |
| WM-Verify-SFT | 是 | 否 | 是 | 否 |
| WM-EMA-Verify-SFT | 是 | 是 | 是 | 否 |
| Full-CoEvolution | 是 | 是 | 是 | 是 |

所有实验必须：

- 同一基础模型；
- 同一训练/测试任务；
- 同一最大步数；
- 同一工具集合；
- 至少3个随机种子；
- 报告均值、标准差或95%置信区间；
- 报告GPU小时和生成Token成本。

---

## 12. 指标定义

### 策略侧

```text
Raw JSON Valid Rate
Tool Name Accuracy
Tool Argument Exact Match
Tool Argument Slot-F1
Invalid Tool Call Rate
SOP Violation Rate
Task Success Rate
Goal Progress
Average Steps on Successful Episodes
Max-Step Truncation Rate
Unnecessary Tool Call Rate
```

### 世界模型侧

```text
Tool Success Prediction Accuracy/F1
Business Delta Exact Match
Business Field Macro-F1
Belief Field Macro-F1
Next User Act Accuracy
Calibration/Brier Score（可后续添加）
Cross-round Forgetting
```

### 数据与成本

```text
成功样本数
失败样本数
修正候选数
回放通过率
各错误码数量
训练GPU小时
推理Token数
checkpoint大小
```

每个比率必须在代码和JSON中记录分子与分母，避免不同图使用不同分母。

---

## 13. 测试计划

### 单元测试

- Schema与原始JSON解析。
- 修正样本Target选择。
- 逐样本加权因果LM损失。
- 因果移位CE。
- 信念before/after。
- 缺失槽位与下一用户行为映射。
- 工具/SOP/结果验证。
- 环境快照导出与恢复。
- EMA参数和buffer更新。
- checkpoint保存与恢复。

### 集成测试

- Mock单任务完整rollout。
- 修正动作从正确状态回放。
- 一次微型LoRA训练后参数改变。
- checkpoint重新加载输出一致。
- 官方环境单任务reset/step。
- 单轮Verify-SFT闭环。
- 两轮小模型共同演化。

### CI

新增GitHub Actions：

```text
Python 3.10/3.11
安装CPU最小依赖
ruff/compileall
pytest（排除需GPU的slow测试）
```

GPU/大模型测试标记为 `@pytest.mark.slow`，不在普通CI下载8B模型。

---

## 14. 配置规范

统一配置示例：

```yaml
experiment:
  name: wm_ema_verify_sft
  seed: 42
  num_rounds: 3
  environment: tau3_retail

features:
  use_world_model: true
  use_ema_distillation: true
  use_verified_corrections: true
  use_multi_round: true

policy:
  model_name_or_path: null
  learning_rate: 1.0e-4
  epochs: 2
  batch_size: 4
  gradient_accumulation_steps: 12
  lora_rank: 16
  lora_alpha: 32
  lora_dropout: 0.05

world_model:
  model_name_or_path: null
  learning_rate: 2.0e-5
  epochs: 3
  batch_size: 2
  gradient_accumulation_steps: 8
  ema_momentum: 0.99
  distill_weight: 0.1
  distill_temperature: 2.0

data:
  train_split: train
  validation_split: validation
  test_split: test
  schema_version: "1.1"

rollout:
  max_steps: 15
  temperature: 0.0
  save_raw_model_output: true

verification:
  require_tool_valid: true
  require_sop_valid: true
  require_no_severe_side_effects: true
```

模型路径、数据路径、GPU编号和本机盘符不得硬编码。

---

## 15. README必须补充

1. 当前系统架构图。
2. 原始CoMAP与客服扩展的关系。
3. Mock环境不是官方τ³的声明。
4. 官方环境版本和安装步骤。
5. 测试命令。
6. Mock冒烟测试命令。
7. Base/Verify-SFT命令。
8. 世界模型训练命令。
9. 完整共同演化命令。
10. checkpoint恢复命令。
11. Demo数据与真实实验结果的区别。
12. 已知限制。

---

## 16. Code Agent执行协议

Code Agent必须按P0→P7顺序执行，每次只完成一个阶段。

每个阶段开始前：

1. 运行`git status`，保护用户现有改动。
2. 列出计划修改和新增的文件。
3. 运行相关现有测试，记录基线。

每个阶段结束后：

1. 运行单元测试和最小集成测试。
2. 报告实际执行的命令和结果。
3. 报告修改文件和关键接口。
4. 报告仍存在的问题。
5. 不得用“代码已写好”代替真实测试结果。

禁止：

- 使用`git reset --hard`或强制覆盖用户修改。
- 用随机error_rate模拟方法提升并作为实验结果。
- 将测试集轨迹用于训练。
- 在未回放验证时保存LLM修正样本。
- 因解析失败而静默替换动作并统计为合法输出。
- 在一个提交中同时重构环境、损失、训练和共同演化全部模块。

---

## 17. 推荐提交拆分

```text
1. chore: clean generated files and add gitignore
2. fix: correct policy correction targets and weighted loss
3. fix: correct causal world-model losses
4. fix: record valid belief transitions and raw outputs
5. feat: add complete environment snapshots and replay verification
6. feat: wire outcome verifier into rollout
7. feat: complete mock verify-sft round
8. feat: add official customer benchmark adapter
9. feat: train and evaluate dual-space world model
10. feat: add LoRA EMA teacher across rounds
11. feat: use WM predictions for verified corrections
12. feat: complete resumable co-evolution loop
13. test: add integration tests and CI
14. docs: document real experiments and limitations
```

---

## 18. MVP完成定义

只有全部满足以下条件，才能声称客服MVP完成：

1. 简化环境和官方基准环境命名明确区分。
2. 原始模型输出、解析结果和fallback均可审计。
3. 信念before/after正确记录。
4. 任务成功由数据库/官方环境结果判定。
5. 修正动作从原动作前状态回放。
6. 修正SFT样本训练的是修正动作。
7. 策略LoRA训练产生并可重新加载真实checkpoint。
8. 世界模型使用无未来泄漏的输入和真实下一状态标签。
9. 因果CE和EMA-KL实现正确。
10. 世界模型预测实际参与修正构造。
11. 至少完成两轮真实共同演化。
12. Base、Verify-SFT、WM-Verify-SFT、WM-EMA-Verify-SFT和Full均可独立运行。
13. 固定测试集从未进入训练。
14. 图表来自真实实验JSON，不来自随机Demo。
15. 测试、配置、日志和checkpoint链条可复现。

在上述条件满足之前，不引入PPO/SDPO、SDFT、多领域训练、复杂心理信念或外部大模型全量伪标注。

---

## 19. Code Agent第一轮任务（直接执行）

第一轮只完成P0和P1，不接官方τ³、不下载8B模型、不运行正式训练：

```text
请基于仓库 https://github.com/gangzZ1/CoMap 的当前main分支执行P0和P1。

目标：清理工程生成文件并修复现有客服训练管线中的确定性正确性错误。

必须完成：
1. 添加.gitignore并停止跟踪pyc/__pycache__。
2. 修复correction样本target选择。
3. 实现真正逐样本加权causal LM loss。
4. 修复策略和世界模型梯度累积尾批次。
5. 修复世界模型hard CE的causal shift。
6. 暂时将结构化损失改成诚实的统一JSON CE+KD，除非实现真实字段mask。
7. 正确记录belief_state_before/after。
8. 修复missing_slots逻辑并实现next_user_act映射。
9. 保存raw_model_output、parse_success和parse_error，修复JSON合法率定义。
10. 修复build_sft_data中的布尔优先级。
11. 为所有修复添加单元测试。

约束：
- 不修改原始ALFWorld/ETO/SDPO功能。
- 不实现官方τ³。
- 不实现共同演化。
- 不以Demo图作为验证结果。
- 不使用破坏性Git命令。

完成后报告：
- 修改文件；
- 测试命令和结果；
- 每个bug的修复说明；
- 尚未解决的问题；
- 下一阶段P2的建议计划。
```
