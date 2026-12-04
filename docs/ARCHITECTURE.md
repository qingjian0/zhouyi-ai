# Zhouyi-AI / CPG-EI 统一认知架构

## 总体定位

CPG-EI 是 Zhouyi-AI 的核心架构与最终研发对象。它将易象启发式认知、动态语义结构、高阶组合、并行候选推演、全局协调、证据治理、自组织学习和原生表达整合为统一计算闭环。Classiang 是其中重要的类象认知能力与原生模型实现路线，不是取代 CPG-EI 的独立总目标。

## 核心结构

1. **Observation / Grounding**：接收文本、多模态、工具和环境观测，保留来源、上下文、时间和不确定性；形成语义单元候选。
2. **Yixiang State & Operator Space**：以阴阳互补、象数结构、时位条件、关系制约和状态变化为启发式，构建可学习、可组合、可证伪的状态表征与算子；不把传统映射固定为不可修改规则。
3. **Dynamic Semantic Structure**：维护对象、属性、事件、角色、关系、状态、证据和版本；连续表示与离散类型/约束协同。
4. **Sparse High-order Composition**：动态超图/超边支持跨位置、非相邻、多元组合；角色敏感、预算受限、可解释并保留证据来源。
5. **Parallel Candidate Generation**：多个组合路径、假设和状态转移并行提出；支持候选召回、共享中间结果、路径竞争和不确定性表达。
6. **Global Coordination & Inference**：执行跨候选约束、冲突检测、证据去重、置信校准、预算分配、反事实比较和收敛/拒绝决策。
7. **Self-organizing Learning**：根据预测误差、证据、反例和任务反馈，受独立验证门控地执行 CREATE/MERGE/SPLIT/PRUNE/RETYPE；结构编辑和参数学习分开审计。
8. **Classiang Cognition**：提供观象取象、立类辨类、比类映射、推类迁移、验类修类等关键认知能力，并与组合和易象算子深度协同。
9. **Evidence, Memory & Lifecycle**：复用既有证据、生命周期和持久记忆权威，不新建重复账本；每个推断可追溯到来源、结构版本和证据。
10. **Native Expression / Optional LLM**：优先发展原生表达与生成路径；外部 LLM/Transformer 可作为解析、教师、表达接口和公平基线，贡献必须单独计量。

## 统一数据流

Observe → Ground → Yixiang State → Semantic Structure → Sparse/High-order Compose → Parallel Propose → Global Coordinate → Infer → Evidence/Counterexample Check → Self-organize → Learn/Remember → Native Express

该流程是反馈闭环而非固定单向流水线。推演失败可触发重新取象或解析；证据冲突可触发关系重分类、结构拆分或候选撤销；新反馈可更新算子和组合策略；预算不足、来源不明或证据不足必须显式拒绝或降级。

## 模型实现原则

- 原生 Classiang/CPG-EI 应逐步统一语言、结构、易象状态和组合机制的训练接口与梯度路径。
- 现有原生结构模型、并行稀疏超边模型、UTF-8 字节语言模型和联合训练入口应先审计复用，再做最小集成；不得复制出第二套互不兼容的模型主干。
- Omega/Transformer 混合模型保留为消融与对照，不作为项目最终架构的默认定义。
- 不预设参数规模；按能力、样本效率、推理成本、内存、延迟和设备约束决定规模。
- 合成实验、单元测试和训练 smoke test 不得被表述为真实语言能力或通用认知能力。

## 架构约束

- 易象先验必须可关闭、可学习、可替换并可证伪。
- 类象映射不等于因果等价；相似度不等于事实。
- 组合搜索必须报告候选数、剪枝数、预算耗尽和截断状态。
- 连续分数、置信度、证据强度和真值状态必须分离。
- 结构更新必须有版本、证据、验证门控和回滚能力。
- 语言接口能力与内部认知能力分别测量。
- 优先复用现有 E09、E12-A6、ZPCM、SROK、CSG-GCR 等模块的有效实现和单一权威边界，禁止重复造账本或生命周期系统。

## 模块接口草案

### SemanticUnit
`id, embedding, type, attributes, provenance, confidence, created_at`

### Hyperedge
`id, member_ids, relation_type, roles, score, evidence_ids, uncertainty, cost`

### ReasoningCandidate
`path_id, assumptions, derived_claims, evidence_ids, contradictions, confidence, compute_cost`

### YixiangState
`bits[6], trigram_lower, trigram_upper, transition, learned_embedding, prior_version`

### EvidenceRecord
`id, source, span, timestamp, reliability, supports, contradicts`

所有 ID 应稳定；任何结论都应能回溯到产生它的单元、超边和证据记录。

## 运行模式

- **解析模式**：将原始输入转换为语义单元。
- **探索模式**：产生多个候选组合，扩大召回。
- **验证模式**：检查证据、反例和逻辑冲突。
- **收敛模式**：在预算内选择最有支持的候选。
- **学习模式**：离线或受控在线更新结构与参数。

## 关键工程约束

- 候选生成和路径评估需支持批处理与并行执行。
- 证据来源去重，避免同源重复证据虚增置信度。
- 图结构更新必须原子化并保留版本。
- 记忆需区分短期工作状态、长期知识和待验证假设。
- 推理过程记录可审计摘要，不要求保存模型隐藏思维链。
- 输入/输出可使用现有语言模型，但应单独测量外部 LLM 对结果的贡献，避免将其能力误算为 CPG-EI 的能力。
