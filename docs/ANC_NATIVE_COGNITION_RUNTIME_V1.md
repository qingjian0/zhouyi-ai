# ANC 原生认知运行时 v1

状态：可执行集成切片；不是 AGI 完成声明，也不是原生自主感知/通用能力验收。

## 1. 本轮实现

`prototype/anc_native_cognition.py` 将仓库既有能力连接为一个可运行认知回路：

```text
Classiang observation + reviewed evidence
  -> native class induction / membership cycle
  -> evidence-bound SymbolGraph
  -> bounded non-autoregressive relation composition
  -> parallel independent critics
       ├─ provenance critic
       ├─ role-structure critic
       └─ condition/context critic
  -> disagreement-triggered counterexample refinement
  -> accept / reject / abstain
  -> append-only ZPCM event + durable report projection
```

入口：`run_anc_native_cognition(request, evidence_catalog, task_id, scope, memory, config)`。

## 2. ANC 的双闭环研究架构

### 内环：多尺度状态动力学
ANC-Ω 语言分支使用隐式状态方程和快/中/慢尺度更新；前向状态只有在收缩条件与后验误差界满足时才报告认证。显式回退与固定点解严格区分。

### 外环：证据锚定的认知自修正
结构图是可追溯的认知工作空间。多个独立 critic 对同一候选进行不同维度检查；只有首轮意见不一致的候选才消耗额外反例扫描预算。决策分为 accept / reject / abstain，不把结构提案直接升级为事实。

### 记忆环：可重放的经验持久化
认知报告先写入 ZPCM append-only domain event，再写入有界检索投影。下一任务按 task signature 检索同域经验；相同 task+graph 的幂等重放不会把自己当作新经验。历史 accept 不直接替代本轮验证；历史 abstain/reject 会触发额外反例扫描，历史 reject 与本轮 accept 冲突时保留 abstain。事件 ID 和报告摘要确定性生成，支持幂等重放。记忆质量最终要以未来任务的迁移收益、干扰保持和错误传播率衡量，而不是以召回条数衡量。

## 3. 本轮可验证性质

- M3 类形成与原生图投影复用既有 `run_native_classiang_cycle`。
- 候选生成复用有界、非自回归 `generate_ordered_compositions`。
- 三个独立 critic 并发执行，结果按稳定候选 ID 聚合。
- 可选接入已训练的 `NativeCompositionScorer` / `NativeRoleBindingModel` 作为第四个学习型结构 critic；未训练模型不会参与决策，模型分数低于阈值只会使候选保持未决。
- 只有首轮意见分歧的候选才触发第二阶段反例扫描，且受 `max_refinements` 限制。
- 所有候选都保留来源证据引用；证据未审核或缺失时不接受。
- 决策不依赖未训练随机神经网络分数；运行时检查学习型 critic 的 `trained_examples > 0`。模型训练数据的权利准入仍由既有训练入口和调用方负责，运行时不伪称独立验真。
- ZPCM 事件和报告投影都使用确定性 ID；可校验 SQLite 完整性和重复执行幂等性。
- 新任务按 task signature 检索同域历史报告；历史不确定/拒绝结果触发额外反例计算，历史结论不会直接替代当前证据审核。
- 搜索状态数、候选数、截断标志、worker 数和 refinement 次数均可记录。
- 真实 CI 微基准（4 候选、4 vCPU、7 次计时）：串行中位数 2.329 ms / p95 2.399 ms；3-worker 并行中位数 3.299 ms / p95 4.390 ms，并行慢约 41.6%。因此加入自适应调度：默认候选数低于 16 时串行，达到阈值再并行；该阈值仍需在更大候选集上重新标定。

## 4. 研究启发与原创边界

相关研究已经指出：
- ATLAS：测试时通过优化记忆来整合当前与历史 token，而不是单纯逐 token 在线写入。https://proceedings.mlr.press/v306/behrouz26b.html
- AMA-Bench：长期 agent 记忆需要评价真实轨迹中的目标与因果信息，而不是只做对话回忆。https://proceedings.mlr.press/v306/zhao26bs.html
- MemoryArena：跨会话记忆必须与后续行动和反馈耦合评测。https://proceedings.mlr.press/v306/he26am.html
- ParaThinker：同预算并行探索多条推理路径，可缓解单一路径早期错误锁定。https://aclanthology.org/2026.findings-emnlp.1469/
- EAGer：按 token 不确定性分配推理分支预算，而非每个问题固定相同计算量。https://proceedings.mlr.press/v306/scalena26a.html
- CL-Bench：持续学习必须测量经验带来的真实增益，并区分原有能力与在线学习收益。https://arxiv.org/abs/2606.05661

ANC 当前可检验的候选差异是：**证据来源约束下的并行异构 critic + 分歧触发的自适应反例计算 + 隐式多尺度状态 + 可重放长期记忆**。这是一项组合式研究假设，不是已经证明的原创性或性能优势。

## 5. 尚未完成的关键能力

1. 三个默认 critic 是可解释规则代理；第四个学习型结构 critic 已接入现有 scorer 接口，但本轮没有审核 Gold 训练权重。
2. 记忆目前驱动候选级计算预算与复核优先级，不更新模型权重；真正持续学习仍需跨任务 Gold 反馈训练与防遗忘评测。
2. 认知运行时尚未将 ANC 隐式状态与结构图 latent 做端到端联合训练。
3. 没有真实跨会话经验任务的迁移收益数据；合成单测只证明接口与逻辑。
4. 没有多模态自主感知、具身执行、在线策略学习或通用规划的端到端证据。
5. 没有 GPU 融合 kernel、真实吞吐/能耗曲线或同预算架构胜出证据。

## 6. 下一阶段验收

- 为 critic 建立审核 Gold 标签和 source-family/group 隔离的训练/验证切分。
- 以 MemoryArena / CL-Bench 风格建立多阶段任务：先学习经验，再在新任务中测迁移收益。
- 对比单 critic、并行 critic、无 refinement、固定 refinement、ANC 自适应 refinement。 测试并行阈值在 4/16/32/64/128 候选上的延迟、CPU 利用率与扩展性。
- 对比无记忆、普通检索记忆、ZPCM 事件记忆；测成功率、迁移增益、干扰后保持、错误记忆传播、token/CPU/GPU 成本。
- 将结构 critic 编码为 ANC 多尺度隐状态，并与语言模型共享训练信号；所有外部 LM/人工输入贡献单独计量。
- 只有真实任务、同预算基线和可复现指标同时通过，才提升架构能力等级。

## 7. 测试

```bash
python -m unittest tests.test_anc_native_cognition -v
python -m unittest tests.test_anc_omega_dynamics tests.test_anc_omega_gradients tests.test_anc_omega_solvers tests.test_anc_omega_classiang tests.test_anc_native_cognition -v
```
