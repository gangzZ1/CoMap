# CoMAP 客服 Agent 实施方案书

## 0. 给 Code Agent 的执行指令

你需要基于公开仓库 `https://github.com/loyiv/CoMAP` 实现一个最小可运行、可测试、可扩展的研究原型：

> 面向工具增强客服 Agent 的“信念—业务双空间世界模型真实状态监督 + EMA 自蒸馏 + 验证增强 SFT”共同演化系统。

本任务不是重新实现 CoMAP，也不是一次性实现完整论文系统。必须先完成单领域 MVP，并确保每个阶段可以独立运行、测试和比较。

执行原则：

1. 保留原有 ALFWorld 代码，不在原文件中硬编码客服逻辑。
2. 通过新增接口和适配器接入客服环境。
3. 优先使用环境真值和程序规则，禁止让 LLM 自己判定工具是否成功或任务是否完成。
4. 第一版策略训练使用 LoRA-SFT，不实现 SDFT、SDPO、PPO。
5. 第一版只接入 τ³-bench Retail 领域。
6. 所有模型输出必须经过 JSON Schema 校验。
7. 每完成一个阶段，先运行单元测试和最小冒烟测试，再进入下一阶段。
8. 不要假设公开 CoMAP 已经实现真正的参数级 EMA；需要在训练代码中明确实现并测试。

---

## 1. 项目目标

系统包含三个可训练/可执行核心：

1. **客服策略模型 Policy**：根据对话历史、当前信念状态、可见业务状态和工具定义，输出下一步策略、工具调用及客服回复。
2. **双空间世界模型 World Model**：预测候选动作执行后的业务状态变化和用户信念变化。
3. **三级验证器 Verifiers**：使用环境规则检查工具调用、SOP 合规性和最终任务结果。

按轮执行以下闭环：

```text
策略采样
→ 环境执行
→ 收集真实业务转移与下一用户行为
→ 更新双空间世界模型并更新 EMA 教师
→ 分析失败动作
→ 生成候选修正动作
→ 环境回放和三级验证
→ 构建验证通过的 SFT 数据
→ LoRA-SFT 更新策略
→ 下一轮采样
```

最终至少支持 2～3 个共同演化轮次，并输出每轮指标。

---

## 2. 第一版范围

### 2.1 必须实现

- τ³-bench Retail 环境适配。
- 查询订单、取消订单、退货/退款三类任务。
- 结构化客服动作协议。
- 业务状态前后快照及差异计算。
- 最小结构化信念状态及转移标签。
- 双空间世界模型训练数据构建。
- 真实标签交叉熵 + EMA 教师蒸馏。
- 工具、SOP、结果三级验证器。
- 成功轨迹和错误修正轨迹的 SFT 数据构建。
- LoRA-SFT 策略训练。
- CoMAP 风格的多轮控制、检查点和指标记录。
- Base、普通 SFT、Verify-SFT、完整方法四组实验入口。

### 2.2 第一版禁止实现

- SDFT 式 on-policy 反向 KL 策略训练。
- SDPO、PPO 或其他强化学习。
- 航空、电信、银行等多领域联合训练。
- 独立训练用户模拟器。
- 情绪、人格、信任程度等不可验证心理状态。
- 使用外部大模型进行全量伪标注。
- 六个独立大模型模块。
- 直接修改 ALFWorld 的文本动作解析器来兼容客服 JSON。

---

## 3. 推荐目录结构

在 CoMAP 仓库内新增以下结构；可根据实际仓库包结构微调，但职责必须保持分离。

```text
comap/
├── customer_service/
│   ├── __init__.py
│   ├── schemas.py
│   ├── state_delta.py
│   ├── belief_tracker.py
│   ├── action_parser.py
│   ├── correction_builder.py
│   ├── reward.py
│   └── verifiers/
│       ├── __init__.py
│       ├── tool_verifier.py
│       ├── sop_verifier.py
│       └── outcome_verifier.py
├── integrations/
│   └── tau3/
│       ├── __init__.py
│       ├── environment_adapter.py
│       ├── customer_agent.py
│       ├── trajectory_exporter.py
│       └── sop_rules/
│           └── retail.yaml
├── world_model/
│   ├── customer_service_dataset.py
│   ├── structured_losses.py
│   └── ema.py
├── training/
│   ├── run_customer_sft.py
│   ├── run_customer_world_model.py
│   └── configs/
│       └── tau3_retail_wm_sft.yaml
└── scripts/
    ├── run_tau3_rollout.sh
    ├── run_tau3_wm_train.sh
    ├── run_tau3_policy_sft.sh
    └── run_tau3_round.sh

tests/
├── customer_service/
├── integrations/tau3/
└── world_model/
```

---

## 4. 统一数据协议

### 4.1 客服动作

策略模型只能输出以下结构：

```json
{
  "strategy": "先完成身份核验",
  "tool_call": {
    "name": "verify_customer",
    "arguments": {
      "customer_id": "C008"
    }
  },
  "response": "为了保障账户安全，请您先确认订单绑定的信息。"
}
```

`tool_call` 可以为 `null`，表示本轮只回复或询问信息。需要实现：

- 严格 JSON 解析。
- JSON Schema 或 Pydantic 校验。
- 工具名规范化。
- 参数类型检查。
- 解析失败时返回结构化错误，不得静默替换成任意默认动作。

### 4.2 业务状态

业务状态来自环境真值，只保存当前任务相关字段：

```json
{
  "customer_id": "C008",
  "identity_verified": false,
  "order_id": "A1024",
  "order_status": "shipped",
  "payment_status": "paid",
  "return_eligible": true,
  "return_status": "not_started",
  "refund_status": "not_started"
}
```

必须区分：

- `environment_business_state`：环境完整真值，仅训练和验证可用。
- `agent_visible_business_state`：策略实际可见状态。

禁止把环境隐藏字段泄漏给策略模型。

### 4.3 最小信念状态

第一版只保留：

```json
{
  "intent": "cancel_order",
  "known_slots": {
    "order_id": "A1024"
  },
  "missing_slots": ["verified_email"],
  "commitment": "unknown",
  "unresolved_issues": ["whether_order_can_be_cancelled"],
  "next_user_act": "provide_identity_information"
}
```

标签来源：

- `intent`：任务目标 + 当前用户行为规则。
- `known_slots`：只来自用户已经表达的信息。
- `missing_slots`：工具 Schema 与 SOP 前置条件自动计算。
- `commitment`：仅标注明确接受、拒绝或不确定，否则为 `unknown`。
- `unresolved_issues`：根据目标完成条件和当前状态计算。
- `next_user_act`：由真实下一轮用户话语映射。

### 4.4 回合记录

扩展 `RolloutStepRecord` 或新增兼容子结构，至少包括：

```python
business_state_before: dict
business_state_after: dict
business_state_delta: dict
belief_state_before: dict
belief_state_after: dict
agent_action: dict
tool_result: dict | None
pred_business_state_after: dict | None
pred_belief_state_after: dict | None
tool_verification: dict | None
sop_verification: dict | None
outcome_verification: dict | None
correction_action: dict | None
correction_verified: bool | None
```

所有 JSONL 数据必须带 `schema_version`。

---

## 5. 双空间世界模型

### 5.1 转移定义

业务转移：

```text
e_(t+1) = T_e(e_t, h_t, a_t, tool_result)
```

信念转移：

```text
b_(t+1) = T_b(b_t, h_t, a_t, e_(t+1), user_response_(t+1))
```

训练阶段可以使用真实工具结果和真实下一用户行为构建标签；动作执行前预测时不能使用未来信息。

### 5.2 输入

```text
task_goal
dialogue_history
business_state_before
belief_state_before
candidate_agent_action
available_tool_schemas
```

### 5.3 输出

```json
{
  "tool_success": true,
  "business_delta": {
    "return_eligible": {
      "before": null,
      "after": true
    }
  },
  "belief_transition": {
    "intent": "return_order",
    "known_slots_added": {
      "return_eligible": true
    },
    "missing_slots": ["return_reason"],
    "commitment": "unknown",
    "unresolved_issues": ["refund_arrival_time"]
  },
  "next_user_act": "provide_return_reason"
}
```

### 5.4 真实状态监督

第一版用一个因果语言模型生成规范化 JSON。必须使用确定性键顺序和统一序列化，以减少无意义的文本差异。

总硬监督损失：

```text
L_hard = 1.0 * L_business + 0.5 * L_belief + 0.5 * L_next_act
```

最低实现可先使用一个目标 JSON 的 Token CE；推荐实现字段 Token Mask，以便分别统计和加权三类损失。

### 5.5 EMA 自蒸馏

学生参数为 `theta`，教师参数为 `phi`。初始化：

```text
phi = theta
```

每次学生优化后更新：

```text
phi = momentum * phi + (1 - momentum) * theta
```

默认：

```yaml
ema_momentum: 0.99
distill_temperature: 2.0
distill_weight: 0.1
```

教师：

- `eval()` 模式。
- 禁止梯度。
- 与学生读取相同世界模型输入。
- 在真实目标 Token 位置计算软分布。

蒸馏损失：

```text
L_KD = T^2 * KL(P_teacher^T || P_student^T)
L_WM = L_hard + lambda_KD * L_KD
```

真实标签始终占主导。EMA 的目的主要是减少多轮训练中的波动和遗忘，而不是替代环境真值。

若使用 LoRA，必须明确 EMA 的对象：第一版优先对 LoRA 可训练参数进行 EMA，并确保教师加载相同基础模型。保存检查点时分别保存学生适配器、EMA 教师适配器和训练状态。

### 5.6 EMA 单元测试

必须测试：

1. 初始化时教师参数等于学生参数。
2. 一次学生更新后，教师参数符合 EMA 公式。
3. 教师参数不产生梯度。
4. 保存并恢复后 EMA 参数不变化。
5. `momentum=0` 时教师等于当前学生；`momentum=1` 时教师保持不变。

---

## 6. 三级验证器

### 6.1 工具验证器

检查：

- JSON 是否合法。
- 工具是否存在。
- 必填参数是否齐全。
- 参数类型是否合法。
- 参数实体是否来自对话或可见状态。
- 当前业务状态是否允许调用。
- 实际工具执行是否成功。

输出：

```json
{
  "passed": false,
  "error_codes": ["MISSING_IDENTITY_VERIFICATION"],
  "details": ["cancel_order requires identity_verified=true"]
}
```

### 6.2 SOP 验证器

规则应配置化，不要散落在代码中。例如：

```yaml
cancel_order:
  preconditions:
    identity_verified: true
    order_status:
      in: [pending, processing]

issue_refund:
  preconditions:
    return_status:
      in: [received, approved]
```

需要验证前置条件、步骤顺序和禁止操作。

### 6.3 结果验证器

根据任务目标检查最终数据库状态，而不是根据客服回复判断成功。

输出至少包括：

```json
{
  "task_success": false,
  "goal_progress": 0.5,
  "satisfied_conditions": ["return_created"],
  "remaining_conditions": ["refund_created"],
  "side_effects": []
}
```

### 6.4 验证器要求

- 核心验证必须是确定性程序逻辑。
- 同一输入多次运行结果一致。
- 错误码必须固定，供数据分析和修正构造使用。
- 不得用 LLM 代替工具成功、SOP 或数据库目标验证。

---

## 7. 验证增强 SFT

### 7.1 数据来源

构建两类正样本：

1. **成功轨迹样本**：原始动作通过工具和 SOP 验证，并使目标进度增加或最终成功。
2. **验证通过的修正样本**：原始动作失败，修正动作经环境回放后通过验证并改善结果。

### 7.2 修正数据构造

输入：

```text
当前对话
可见业务状态
当前信念状态
原错误动作
世界模型预测后果
工具/SOP/结果验证反馈
```

输出：

```json
{
  "strategy": "先查询退货资格",
  "tool_call": {
    "name": "check_return_eligibility",
    "arguments": {"order_id": "A1024"}
  },
  "response": "订单已经发货，我先为您确认退货资格。"
}
```

### 7.3 修正动作必须回放验证

必须实现环境快照或可重复重放：

1. 保存错误动作前状态。
2. 从相同状态执行修正动作。
3. 重新运行工具与 SOP 验证。
4. 继续任务或计算目标进度。
5. 仅当修正动作合法且结果优于原动作时进入 SFT 数据。

禁止仅凭生成模型声称“修正正确”就加入训练集。

### 7.4 策略 SFT

策略输入：

```text
dialogue_history
agent_visible_business_state
belief_state
available_tools
```

策略输出为统一客服动作 JSON。

第一版建议：

```yaml
policy_training:
  method: lora_sft
  lora_rank: 16
  lora_alpha: 32
  lora_dropout: 0.05
  learning_rate: 1.0e-4
  epochs: 2
  success_sample_weight: 1.0
  correction_sample_weight: 1.5
```

超参数是初始值，必须写入配置文件，不得硬编码。

---

## 8. 共同演化轮次

实现以下主循环：

```python
for round_id in range(num_rounds):
    trajectories = rollout(policy, environment, split="train")

    wm_dataset = build_world_model_dataset(trajectories)
    world_model, ema_teacher = train_world_model(
        student=world_model,
        teacher=ema_teacher,
        dataset=wm_dataset,
    )

    verification = verify_trajectories(trajectories)

    correction_dataset = build_verified_corrections(
        trajectories=trajectories,
        world_model=world_model,
        verification=verification,
        environment=environment,
    )

    policy = train_policy_sft(
        policy=policy,
        success_samples=get_success_samples(trajectories),
        correction_samples=correction_dataset,
    )

    evaluate_and_save(round_id, policy, world_model)
```

每轮必须固定测试集，不允许把测试轨迹加入训练数据。

检查点至少保存：

```text
round_N/
├── policy/
├── world_model_student/
├── world_model_ema_teacher/
├── optimizer_state/
├── metrics.json
└── config_snapshot.yaml
```

---

## 9. 实施阶段与验收标准

### 阶段 A：仓库与环境冒烟测试

任务：

- 安装并运行 CoMAP 原始 dry-run 或最小入口。
- 接入 τ³ Retail。
- 完成 1 个任务、1 个回合的环境执行。

验收：

- 能获得工具调用前后数据库快照。
- 能保存完整 JSONL 轨迹。
- 原 CoMAP ALFWorld 路径未被破坏。

### 阶段 B：数据协议和验证器

任务：

- 实现动作、状态、信念 Schema。
- 实现业务差异计算。
- 实现三级验证器。

验收：

- 合法/非法工具调用测试全部通过。
- SOP 边界情况测试全部通过。
- 结果验证与环境目标一致。
- 同一轨迹重复验证完全确定。

### 阶段 C：Verify-SFT 基线

任务：

- 暂不使用世界模型。
- 用环境规则构造成功和修正样本。
- LoRA-SFT 更新策略。

验收：

- Base 与 Verify-SFT 均可独立运行。
- Verify-SFT 至少不降低 JSON 合法率和工具合法率。
- 输出训练样本统计和错误类别分布。

### 阶段 D：双空间世界模型

任务：

- 构建真实业务/信念转移数据。
- 训练结构化输出世界模型。
- 分别评估业务和信念预测。

验收：

- 输出 JSON 合法率。
- 输出业务字段准确率/Delta-F1。
- 输出信念字段 Macro-F1。
- 输出下一用户行为准确率。

### 阶段 E：真正的 EMA 自蒸馏

任务：

- 实现训练步级 EMA。
- 实现 Masked KL。
- 保存并恢复 EMA 教师。

验收：

- EMA 单元测试全部通过。
- 能分别关闭/开启 KD。
- 记录学生与 EMA 教师在验证集上的损失和预测稳定性。

### 阶段 F：世界模型增强的修正 SFT

任务：

- 用世界模型预测候选动作后果。
- 结合验证反馈生成修正动作。
- 环境回放筛选修正样本。

验收：

- 每条修正样本保留原错误码、预测后果和回放结果。
- 未通过回放的样本不得进入训练集。
- 可单独运行 WM-Verify-SFT。

### 阶段 G：2～3 轮共同演化

验收：

- 每轮检查点可恢复。
- 固定测试集上输出完整指标。
- 训练集、验证集、测试集任务 ID 无重叠。
- 能生成轮次对比表。

---

## 10. 必须实现的实验组

| 实验组 | 世界模型 | EMA 蒸馏 | 验证修正 | 多轮更新 |
|---|---:|---:|---:|---:|
| Base | 否 | 否 | 否 | 否 |
| SFT | 否 | 否 | 否，仅成功轨迹 | 否 |
| Verify-SFT | 否 | 否 | 是 | 否 |
| WM-Verify-SFT | 是 | 否 | 是 | 否 |
| WM-EMA-Verify-SFT | 是 | 是 | 是 | 否 |
| Full-CoEvolution | 是 | 是 | 是 | 是 |

禁止只报告最终完整方法。所有组件必须可通过配置开关独立关闭。

---

## 11. 评测指标

### 策略与工具

- JSON Valid Rate。
- Tool Name Accuracy。
- Tool Argument Exact Match / Slot-F1。
- Invalid Tool Call Rate。
- SOP Violation Rate。
- Task Success Rate。
- Goal Progress。
- 平均完成轮数。
- 不必要工具调用次数。

### 世界模型

- Tool Success Prediction Accuracy / F1。
- Business Delta Exact Match。
- Business Field Macro-F1。
- Belief Field Macro-F1。
- Next User Act Accuracy。
- JSON Valid Rate。
- 不同轮次的遗忘程度。

### 成本

- 每轮轨迹数。
- 世界模型训练 GPU 小时。
- 策略训练 GPU 小时。
- 推理 Token 数。
- 修正候选生成数及回放通过率。

---

## 12. 数据泄漏和正确性要求

1. 策略模型不能看到未来工具结果、下一用户回复或环境隐藏状态。
2. 世界模型动作前预测不能看到 `state_after`。
3. 构造训练标签时才允许读取真实下一状态。
4. 训练、验证、测试按任务 ID 划分。
5. 同一任务的不同采样轨迹不能跨训练和测试集合。
6. 所有模型输入字段必须记录到日志，方便审计泄漏。
7. 世界模型生成的预测不能直接当作业务真值。

---

## 13. 配置要求

新增统一 YAML 配置，至少包含：

```yaml
experiment:
  seed: 42
  num_rounds: 3
  domain: retail

features:
  use_world_model: true
  use_ema_distillation: true
  use_verified_corrections: true
  use_multi_round: true

world_model:
  model_name_or_path: null
  max_input_length: 2048
  max_target_length: 256
  learning_rate: 2.0e-5
  epochs: 3
  ema_momentum: 0.99
  distill_weight: 0.1
  distill_temperature: 2.0
  business_weight: 1.0
  belief_weight: 0.5
  next_act_weight: 0.5

policy:
  model_name_or_path: null
  learning_rate: 1.0e-4
  epochs: 2
  lora_rank: 16
  lora_alpha: 32
  lora_dropout: 0.05

data:
  train_split: train
  validation_split: validation
  test_split: test
  schema_version: "1.0"
```

不得在源码中硬编码本地绝对路径、GPU编号、模型名称或数据集路径。

---

## 14. Code Agent 工作方式

Code Agent 应按以下方式执行：

1. 首先检查仓库结构、依赖、现有训练入口和工作树状态。
2. 输出简短实现计划，列明将新增和修改的文件。
3. 每次只完成一个阶段，避免一次性提交大规模不可验证修改。
4. 优先写 Schema、纯函数、适配器和单元测试，再写训练代码。
5. 复用 CoMAP 的 RoundManager、checkpoint、日志和已有世界模型工具。
6. 不覆盖用户已有修改，不使用破坏性 Git 命令。
7. 每个阶段结束后运行相关测试并报告结果。
8. 遇到 τ³ API 与方案假设不一致时，以实际 API 为准，增加适配层，不把环境对象直接传播到训练代码。
9. 若需要做超出第一版范围的架构选择，先停止并说明取舍，不擅自扩大任务。

---

## 15. 最终交付物

完成后应提供：

- 可运行的 τ³ Retail 适配器。
- 双空间轨迹 JSONL 示例。
- 三级验证器及测试。
- Verify-SFT 训练入口。
- 双空间世界模型训练入口。
- 真正的 EMA 教师和 Masked KL 实现。
- 世界模型增强修正数据构建器。
- 2～3 轮共同演化入口。
- 六组实验配置。
- 指标汇总脚本。
- README：安装、数据准备、单轮运行、完整运行、恢复检查点和评测命令。
- 已运行测试清单和当前已知限制。

---

## 16. 完成定义

只有满足以下条件才算 MVP 完成：

1. 从固定 τ³ Retail 训练任务采样出有效客服轨迹。
2. 验证器能够确定性发现工具、SOP 和结果错误。
3. 双空间世界模型能用真实状态转移训练并输出合法 JSON。
4. EMA 是参数级真实更新，而不是复制学生目录。
5. 修正动作经过相同环境状态回放验证。
6. 策略可以通过 LoRA-SFT 更新并重新评测。
7. Base、Verify-SFT、WM-Verify-SFT 和完整方法可分别运行。
8. 至少完成两轮共同演化并生成可比较指标。
9. 无训练/测试泄漏。
10. 所有关键模块有测试，失败时给出明确错误而不是静默降级。

在以上 MVP 稳定之前，不添加 SDFT、SDPO/PPO、多领域、外部教师全量伪标注或复杂心理信念字段。
