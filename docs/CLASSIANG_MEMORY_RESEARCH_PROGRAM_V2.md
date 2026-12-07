# ZhouyiAI 多层认知记忆架构：缺陷审计与研究计划 V2

状态：研究设计 / 未实现 / 未通过能力验收
适用范围：CPG-EI 总体架构、原生 Classiang、现有 ZPCM/M2/SymbolGraph 与 #719 → #736 → #748 研究栈
原则：不预设当前双时间尺度记忆最优；不把合成检索准确率解释为自然语言理解或推理能力。

## 1. 执行摘要

当前 #748 的双时间尺度候选在一个很小的合成键值任务上优于当前单记忆候选，但证据不足以支持进入默认模型。其任务为 16 个离散键、8 个离散值，训练 2–6 次写入，评估 2–12 次写入，只有 unique-key 与 repeated-key 两类，三随机种子。模型输入是 one-hot 写入/查询，不涉及自然语言语义、真实事件抽取、时间冲突、多跳证据整合或开放世界泛化。

因此，当前的核心问题不只是“记忆矩阵是否更好”，而是完整记忆闭环：观察与抽取 → 写入决策 → 表示与索引 → 检索 → 证据整合 → 推理 → 置信度/拒答 → 更新/撤销 → 持续学习。

建议把神经快速记忆作为可替换的内部计算组件，与现有持久化证据层、结构知识层和 CPG-EI 推理控制层组合。不同层应有不同的数据契约、生命周期、正确性要求和评测，不应强行压进一个可微矩阵。

## 2. 当前实现审计

### 2.1 合成基准的外推边界

现有 benchmark 的任务生成器直接产生离散 one-hot key/value。它验证的是：在给定有限键空间中，模型能否从此前写入的键值映射中找回值，及重复键时能否选择最后一次写入。

它没有验证：
- 语义等价表达、同义改写、代词/省略、实体别名和跨语言表达；
- 写入内容是否真实、是否重要、是否应该保存；
- 相互矛盾的陈述、来源权威性、证据时间和有效时间；
- 多个片段联合才能回答的问题，以及错误证据/相似干扰项；
- 关系链、因果链、类象迁移、反例拒绝与开放集新概念；
- 记忆预算受限时的淘汰、压缩、合并、恢复和撤销；
- 生成质量、next-byte NLL、事实忠实度和自然语言泛化。

训练只覆盖 2–6 次写入，测试到 12 次写入，长度外推幅度有限。三随机种子只提供早期方差观察。现有 GRU 是小型通用控制，不是完整 #719 模型；各模型匹配优化步数/样本量，不代表 FLOPs、内存带宽或硬件时间公平。

### 2.2 双时间尺度候选的机制风险

1. **连续键干扰**：Delta Rule 的精确覆盖结论只对理想 one-hot/正交键成立。学习到的 softmax 稠密键不是正交地址，更新一个键可能改变相似键的读值。
2. **固定矩阵容量**：两个路径仍把历史压缩进固定大小的 K×V 状态；写入数量、键相似度、值维度增加时可能出现干扰与信息损失。
3. **遗忘不可解释**：逐 token 衰减由输入投影控制，但没有显式的事件重要性、有效期、来源可信度和任务相关性策略。固定 token 衰减也不等同于按事件/时间遗忘。
4. **快路径顺序执行**：Delta Rule 当前是 token loop。短任务准确率优势不能证明长序列吞吐、GPU 利用率或并行训练优势。
5. **双路径成本**：状态为 272 个标量（当前单头配置），是两个独立路径之和；需按 batch、层数、头数、精度和并发流量换算实际显存。
6. **读取方式单一**：当前是当前隐状态投影出 query 后直接读状态；没有显式的多查询、迭代检索、候选重排、证据聚合和检索失败检测。
7. **共享坐标空间风险**：快慢路径共享 Q/K/V 投影有利于坐标一致，但也可能造成表示瓶颈；需要与独立投影、部分共享和分层键空间比较。
8. **缺少置信度与拒答**：归一化读出不自动提供“没有可靠记忆”的校准信号。
9. **查询位置没有显式写入屏蔽**：当前 benchmark 把 query token 作为序列最后一步送入记忆模块，而三个模块都会对每个位置计算学习型 write gate；benchmark 并未通过独立 write_mask 强制 query 位置不写入。因此 query token 可能污染当前读取状态，模型也可能靠学习“少写 query”弥补。必须增加显式写入掩码，并对 read-before-write / read-after-write 语义分别测试。
9. **尚未接入原生语言模型**：没有证明它能改善 #719 的 next-byte NLL、提示敏感度、长文生成、事实忠实度或反塌缩指标。
10. **不是持久记忆**：运行态张量不能替代 ZPCM/M2 的来源、时间、证据、事务、恢复和审计职责。

### 2.3 系统级缺口

- 写入前：缺少统一的事件/事实抽取质量、重要性、重复检测和来源绑定评估。
- 写入时：缺少 ADD / UPDATE / SUPERSEDE / INVALIDATE / RETRACT / MERGE 的显式语义与事务规则。
- 检索时：缺少 lexical + dense + temporal + graph + exact identifier 的混合检索及可学习路由。
- 读取后：缺少证据去重、冲突显式化、来源加权、时间有效性判断和多跳组合。
- 推理时：缺少类象映射适用条件、反例搜索、关系保持检验与因果/相关性区分。
- 学习时：缺少持续学习的遗忘/保留、分布漂移、灾难性遗忘和记忆污染测试。
- 运维时：缺少冷启动、状态 checkpoint、损坏恢复、隐私删除、来源撤销和多会话隔离的端到端验收。

## 3. 研究参考与可迁移结论

以下是候选参考，不代表直接照搬；所有论文方法必须在相同数据和预算下复现/对照。

### 神经序列记忆
- Titans, NeurIPS 2025：测试时学习的神经长期记忆，讨论短期注意力、长期神经记忆与持久参数的分工；可研究 surprise/写入强度、momentum、weight decay/遗忘、chunkwise 训练。https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html
- Gated Delta Networks / Gated DeltaNet, ICLR 2025：门控擦除与 delta 精确修改互补，并提出面向硬件的并行训练算法；必须作为当前顺序 Delta Rule 的强基线。https://arxiv.org/abs/2412.06464
- Stable Gated DeltaNet-2 (2026 preprint)：报告 GDN-2 长上下文训练中的非正规擦除算子导致状态增长问题，并研究对称擦除和受控残差写入；应复核理论、实现与适用条件，不直接假设优于 Gated DeltaNet。https://arxiv.org/abs/2611.34051
- Mamba-2 / state-space duality：作为吞吐和固定状态序列模型基线；重点测实际 kernel、吞吐和长度外推，不只比参数数。
- Titans 与 Gated DeltaNet 应分开对照：前者包含测试时学习的非线性神经记忆与 chunkwise 优化，后者是结构化 gated delta 递归；不可把二者笼统称为同一种 Delta Rule。

### 概率记忆与持续学习
- *Memory by Design: Probabilistic Sequence Layers* (2026)：以 Bayesian filtering 联合维护关联均值与协方差；协方差可表达记忆方向上的不确定性，并调节后续写入增益。应作为 collision、uncertainty 和 OOD 校准基线，而不是只比较 top-1 recall。https://arxiv.org/abs/2605.31163
- MESU, *Bayesian continual learning and forgetting in neural networks* (Nature Communications 2025)：以参数不确定性调节可塑性，并研究 catastrophic forgetting、catastrophic remembering 与不确定性退化。可迁移的是“重要性/不确定性控制更新”的实验假设，不应直接照搬其视觉任务结论。https://www.nature.com/articles/s41467-025-64601-w
- MIRAS（MONETA、YAAD、MEMORA 等）：把记忆更新看作不同优化目标/规则的设计空间；应挑选可复现目标与相同数据预算做消融，不应把 Titans、DeltaNet 和 MIRAS 混为同一种算法。https://research.google/blog/titans-miras-helping-ai-have-long-term-memory/

### 主动记忆管理与失效记忆
- UMA, *Learning to Remember: End-to-End Training of Memory Agents for Long-Context Reasoning* (EMNLP 2026)：联合学习结构化记忆 CRUD 与问答，适合研究下游任务驱动的写入/维护策略；必须防止奖励投机，并保留原始上下文检索。https://aclanthology.org/2026.emnlp-main.1299/
- Memora, *From Recall to Forgetting* (Findings of ACL 2026)：强调长期记忆中的过期/失效信息复用，并提出 forgetting-aware 评测。应增加 stale-memory misuse、事实更新/撤销和历史时点查询，而非只奖励记得更多。https://aclanthology.org/2026.findings-acl.1337/
- 外部记忆并不会消除持续学习难题：表示方式和检索组织本身也会造成负迁移与遗忘。https://arxiv.org/abs/2604.27003

### 外部/结构/智能体记忆
- A-Mem, NeurIPS 2025：动态索引、链接和历史记忆演化；可借鉴关系更新候选，但必须保留原始证据和可撤销变更。https://papers.nips.cc/paper_files/paper/2025/hash/19909c36f51abc4856b4560aff3d36d6-Abstract-Conference.html
- ZPCM/M2：ZhouyiAI 已有来源可追溯、证据持久化与检索支撑，应复用并强化其与神经记忆的接口，而不是另造重复持久库。
- Hybrid RAG：词法、稠密向量、时间和图结构检索互补；研究路由与重排，不假定单一 embedding 足够。

### 评测
- LongMemEval, ICLR 2025：信息抽取、多会话推理、时间推理、知识更新、拒答；提出 indexing/retrieval/reading 分解。https://proceedings.iclr.cc/paper_files/paper/2025/hash/d813d324dbf0598bbdc9c8e79740ed01-Abstract-Conference.html
- LoCoMo, ACL 2024：长达约 600 turns、平均约 16K tokens、最多 32 sessions，覆盖 QA、事件摘要和多模态对话；测试长程时间与因果动态。https://aclanthology.org/2024.acl-long.747/
- LongBench, ACL 2024：中英文多任务长文本基准，覆盖单/多文档 QA、摘要、few-shot、合成任务和代码。https://aclanthology.org/2024.acl-long.172/
- LongBench v2：真实复杂任务，长度从 8K 到 2M words，强调深层理解与推理。https://arxiv.org/abs/2412.15204
- UTILMEM (2026)：关注分散证据整合、隐式相关记忆、任务型综合和语义干扰；说明检索到证据不等于正确使用。https://arxiv.org/abs/2608.30508
- MemoryArena, ICML 2026：多会话、任务相互依赖的 agent-memory-environment 闭环；评估记忆是否能帮助后续行动，而不是只测问答回忆。https://proceedings.mlr.press/v306/he26am.html
- WorldMemArena (2026)：多模态行动-世界交互记忆，显式诊断写入、维护、检索和使用四阶段。即使当前先做文本，也可借鉴其生命周期诊断。https://arxiv.org/abs/2605.29341
- RULER, COLM 2024：可控长度与复杂度，覆盖多 needle、multi-hop tracing 和 aggregation；适合作为长上下文压力测试，但论文也指出合成代理任务不能替代真实任务。https://arxiv.org/abs/2404.06654

## 4. 候选总体架构：分层记忆，而非单一大矩阵

建议研究以下逻辑层，允许实现共享参数，但必须保持接口和责任边界清晰：

### L0 工作记忆
当前窗口、局部注意力/短程状态、正在处理的任务和临时中间结果。要求精确、低延迟、随任务结束可清理。对照 sliding-window attention、短上下文 Transformer/GRU。

### L1 快速可微记忆
用于当前序列内的即时绑定、局部覆盖和临时状态更新。候选：parallel Gated DeltaNet、Stable Gated DeltaNet-2、chunkwise DeltaNet、Titans-style neural memory、当前 Delta Rule。不得将临时态当成权威事实。

### L2 关联/事件记忆
以事件、关系、实体和时间为索引，保留可组合的稀疏关联。候选：多头 fast-weight、稀疏键槽、动态记忆图、事件片段索引。必须比较连续键与离散/混合键、单步与多跳查询、密集与稀疏容量。

### L3 持久证据记忆
复用 ZPCM/M2：原始来源、证据片段、来源权限、时间戳、有效时间、版本、冲突、撤销与事务审计。所有摘要/派生记忆必须可回溯至证据；删除或撤销必须传播到派生索引。

### L4 认知推理与控制
CPG-EI/类象系统：生成多个稀疏候选、结构映射、关系保持检验、反例搜索、证据协调、置信度与拒答。控制器选择 L0–L3 的查询方式、计算预算和停止条件。

核心数据流：
Observe → Ground/Extract → Candidate Write → Provenance Check → Index → Retrieve → Evidence Fuse → Compose/Infer → Counterexample Check → Calibrate/Abstain → Answer → Feedback/Update.

## 5. 必须比较的模型族

不要只跑“加法 / Delta / 双时间尺度”。最小候选矩阵：

1. Query-only / no-memory。
2. Diagonal scan / GRU / Mamba-2 类序列基线。
3. Sliding-window attention 与局部 attention + recurrent state。
4. Additive fast-weight memory。
5. Sequential Delta Rule。
6. Parallel Gated DeltaNet（优先复现强基线）。
7. Stable Gated DeltaNet-2（若论文实现和许可可复核）。
8. Titans-style neural long-term memory（按论文核心更新规则复现）。
9. 当前 dual-timescale（共享 QKV）。
10. Dual-timescale（独立 QKV、部分共享 QKV 两个消融）。
11. Sparse slot / key-value memory 与动态容量变体。
12. Hybrid memory controller：神经快速态 + ZPCM/M2 持久证据检索 + SymbolGraph/关系索引。

所有比较需报告参数量、状态大小、FLOPs/近似计算量、吞吐、峰值内存、首 token/每 token 延迟、精度和任务成绩。相同参数量与相同计算预算分别报告，不混成一个“公平比较”。

## 6. 新评测矩阵

### A. 基础机制
- unique/repeated key、last-write-wins、精确删除、撤销、no-op。
- 键相似度/碰撞率从低到高，正交/稠密/噪声键。
- 值维度、键数、头数、写入次数、batch、chunk 长度扫描。
- query 距离、多个 query、查询顺序变化、未知 key 和无答案查询。
- 单次写入错误、连续覆盖、旧值恢复、删除后残留检查。

### B. 语义与干扰
- 同义改写、别名、指代、省略、跨句/跨会话指向。
- 相似但不同实体、同名实体、近义关系、反事实干扰。
- 相关证据密集度、错误证据比例、证据顺序打乱。
- 语义检索与精确标识符检索分别统计。
- 位置深度扫描（开头/中间/末尾），防止只测单一查询位置；多 needle、multi-hop tracing 与 aggregation 按 RULER 思路扩展。

### C. 时间与冲突
- 事件时间 vs 记录时间（valid time / transaction time）。
- 新事实更新旧事实、旧事实被撤销、部分更新、来源冲突。
- “曾经/现在/未来/截至某日”查询。
- 过期信息、周期性事实、长期稳定事实。
- 时间顺序颠倒和未来信息泄漏测试。

### D. 多跳推理与 CPG-EI
- 2–5 跳实体/事件关系链。
- 分散在多个会话的证据合并。
- 结构类比与表面相似对照。
- 关系保持映射、适用条件、反例拒绝。
- 因果/相关区分、竞争假设和证据冲突。
- 无足够证据时明确拒答，而不是猜测。

### E. 长度与持续学习
- 16/32/64/128/256/512/1K/4K/16K 次写入（可按硬件分阶段）。
- train/test 长度外推、实体/关系/模板 OOD。
- 任务切换、分布漂移、连续增量学习。
- 新知识收益与旧知识保留（forward/backward transfer、forgetting）。
- 状态 checkpoint、恢复、分块续跑和跨会话重启。

### F. 语言模型集成
- 使用 #719 原生 Classiang 的固定 checkpoint 做严格配对消融。
- 先冻结主干，只训练 memory adapter；再做联合微调。
- next-byte NLL/perplexity、长文 NLL、prompt sensitivity、生成重复率、跨提示公共片段、UTF-8 有效率、事实一致性、证据引用准确率。
- 比较无记忆、当前 #719、#719+#736、#719+单记忆、#719+双时间尺度、#719+外部检索、混合控制器。
- 训练/验证/locked-test 严格隔离，所有候选使用相同数据和 token 预算。

## 7. 评测指标

不得只用 top-1 accuracy。至少报告：

- Retrieval：Recall@k、MRR、nDCG、精确匹配率、无答案拒绝率。
- Evidence use：证据覆盖率、支持/矛盾引用比例、答案事实一致性、干扰抵抗率。
- Temporal：时间有效性准确率、更新/撤销正确率、过期事实误用率。
- Reasoning：多跳 EM/F1、关系链准确率、反例拒绝率、跨域迁移 OOD。
- Calibration：Brier、ECE、风险-覆盖曲线、选择性准确率。
- Continual learning：新任务适应、旧任务保留、遗忘率、恢复一致性。
- Systems：参数、state bytes、峰值 RSS/VRAM、FLOPs、tokens/s、首 token/每 token latency、能耗（有可测硬件时）。
- Language：next-byte NLL、UTF-8 有效率、重复/塌缩指标、人工盲评或独立裁判评估。

按 seed、任务模板、来源族、实体族和长度分别报告均值、标准差/置信区间；避免只给聚合平均值。

## 8. 研究实验顺序与晋级门槛

### Gate 0 — 可复现与基线审计
固定 #719/#736/#748 精确 SHA；下载并解析现有 CI artifact；确认参数、状态、耗时、seed、数据生成器和指标计算。重跑基准并独立复算结果。任何不一致先修复报告，不扩模型。

### Gate 1 — 合成机制扩展
增加键/值规模、相似键碰撞、噪声、干扰、长写入、多个 query、无答案、删除/撤销、顺序和分块对照。加入并行 Gated DeltaNet 与更强 GRU/Mamba/局部注意力基线。

晋级要求：在预注册的任务族上有稳定提升；不是只在重复键任务提升；容量增长时退化可解释；状态/吞吐成本可接受。

### Gate 2 — 语义记忆
采用可控合成语言和许可清晰的公开数据，测试别名、指代、时间、冲突、多跳、干扰和拒答。先测检索，再测证据使用。必须保留原始来源和 gold rationale/支持片段。

晋级要求：比强 RAG/混合检索基线更好，且不增加无证据断言；错误记忆可更新、撤销并可审计。

### Gate 3 — 持久化/神经记忆互操作
把临时神经状态与 ZPCM/M2 事件/证据接口连起来。设计明确协议：写入候选、证据回执、索引版本、冲突状态、撤销事件、checkpoint 和重建。故障注入、重复提交、断电/恢复和多会话隔离均要测。

晋级要求：持久层可恢复且证据链完整；神经缓存损坏/过期不会污染权威数据。

### Gate 4 — CPG-EI 推理使用
把检索证据送入稀疏高阶组合与类象映射，测试多路径候选、关系保持、反例拒绝、竞争假设和计算预算。与不使用记忆、只用 RAG、只用结构图、只用神经记忆逐项消融。

晋级要求：真实任务上的推理提升来自证据组合，不是词面相似或模板捷径。

### Gate 5 — 原生语言模型集成
在固定 #719 checkpoint 上做可回滚 adapter 实验；先冻结主干，再小范围联合训练。绝不修改默认模型或 tokenizer，直到 locked-test 与生成质量门槛全部通过。

晋级要求：next-byte NLL 不退化或有明确收益；生成质量、UTF-8、提示敏感度、长文一致性、证据忠实度与效率同时过线。

## 9. 实施优先级

P0（先做）：
- 固定精确 SHA、复核 V3 artifact、补齐可复算指标与真实成本。
- 修正 benchmark 命名/说明，明确它是 one-hot associative recall，不是 semantic memory。
- 新增 collision/distractor/no-answer/deletion/temporal 基准生成器。
- 给 additive / delta / dual 模块增加显式 write_mask（支持 padding、query-only、read-only 位置），并保证 query-only 位置不改变最终状态；加入 write-before-read 与 read-before-write 契约测试。
- 加入 parallel Gated DeltaNet 强基线，先验证可用实现和正确性。

P1：
- Titans-style、Stable Gated DeltaNet-2、独立/共享 QKV 双时间尺度对照。
- 语义记忆数据集与 LongMemEval/LoCoMo/UTILMEM 评测适配。
- ZPCM/M2 证据写入与神经态缓存接口设计。

P2：
- CPG-EI 多跳推理/类象映射闭环。
- 固定 #719 checkpoint 的 adapter 消融。
- 设备级推理优化与部署研究。

## 10. 关键决策

- 当前 dual-timescale 仅是合成任务最佳候选，不是最终架构。
- 不建议继续盲目增加记忆矩阵层数或扩大 hidden state；先测碰撞、容量、证据使用和真实成本。
- 优先复现 parallel Gated DeltaNet，再决定保留当前 sequential Delta Rule 作为研究对照还是替换为并行实现。
- Titans 是重要的不同机制路线，必须独立实现/对照，不应直接拼接到双时间尺度。
- 长期记忆优先复用 ZPCM/M2；神经记忆只做有界缓存/工作状态，不能成为唯一事实来源。
- 最终架构很可能是混合系统，但是否采用由消融和端到端任务决定。
- 本文是研究计划，不代表上述实验、复现、实现或能力验收已经完成。

## 11. 执行约束

当前研究 PR 栈 #719 → #736 → #748 均为 Draft。不得单独合并 #748，不得修改 dev/main 默认路径，不得触碰 locked-test 数据或正式 Gold 状态。每个实验必须记录代码 SHA、数据 SHA、参数配置、随机种子、硬件、命令、日志、artifact 和指标复算脚本。


## 12. 2026-12-07 execution addendum: query-write isolation and Integral DeltaNet

### 12.1 Query-write isolation: implementation and verified result

- Code head: `c296a9ffb09ba0edd9fc89584f7a8a3d4c7aecf1`.
- `write_mask` is implemented in additive, delta-rule and dual-timescale scans. False positions preserve state exactly (no write and no decay) while still producing a read from the existing state.
- The recall benchmark now derives the mask from its explicit write marker and passes it to all three memory models. The query marker is read-only. This fixes a benchmark validity gap: earlier benchmark runs had not actually exercised the mask, so their metrics must not be treated as query-write-isolated results.
- Focused CI run: https://github.com/qingjian0/zhouyi-ai/actions/runs/47783082693 — 29 unit tests passed, prototype compilation passed, and the six-model/two-scenario/three-seed benchmark completed successfully. Artifact: https://github.com/qingjian0/zhouyi-ai/actions/runs/47783082693/artifacts/16043866068 . Full research-branch validation is a separate run and must be checked independently.

Corrected benchmark (percent accuracy; 16 keys, 8 values; train writes 2–6, eval writes 2/4/6/8/10/12; 3 seeds):

| Model | Parameters | State scalars | Unique all / 8–12 | Repeated all / 8–12 |
|---|---:|---:|---:|---:|
| Query-only | 216 | 0 | 12.33 / 12.11 | 12.75 / 12.60 |
| Diagonal scan | 3,024 | 26 | 36.06 / 28.50 | 38.07 / 31.08 |
| Vanilla GRU | 4,428 | 26 | 36.37 / 28.20 | 37.85 / 30.71 |
| Additive memory | 2,286 | 144 | 71.48 / 56.98 | 69.69 / 55.58 |
| Delta-rule memory | 2,286 | 128 | 67.48 / 55.10 | 72.09 / 61.66 |
| Shared-QKV dual timescale | 2,383 | 272 | 77.51 / 65.39 | 76.60 / 65.87 |

The corrected run still supports dual-timescale as the strongest candidate among these six on this narrow synthetic task. It does not establish natural-language memory or reasoning quality. Optimizer steps/examples are matched, not FLOPs, state bytes, or wall-clock compute; do not claim a compute-matched win.

### 12.2 New high-priority alternative: Integral DeltaNet

The November 2026 paper *Integral DeltaNet: Improved Linear Attention with Adaptive Memory Integration* (arXiv:2611.32063) and its MIT-licensed author implementation introduce a materially different slow-memory design. Instead of writing incoming key/value pairs independently into a second additive memory, it first updates a fast KDA/Gated-DeltaNet-2 state \(S_t\), then integrates the *updated fast state* into a slow state \(X_t\) with per-channel integration gates. Readout uses per-channel gates to combine the current fast state and the accumulated history. The paper derives a chunkwise-parallel training formulation and reports 340M/1.3B parameter experiments on 15B/100B tokens.

References:
- Paper: https://arxiv.org/abs/2611.32063
- Official implementation: https://github.com/junsoo424/Integral-DeltaNet
- Gated DeltaNet official implementation: https://github.com/NVlabs/GatedDeltaNet
- Gated DeltaNet-2 official implementation: https://github.com/NVlabs/GatedDeltaNet-2

Why this matters to ZhouyiAI: the current shared-QKV dual-timescale prototype has a fast delta state plus a slow additive trace of incoming writes, fused with a per-head scalar mixer. Integral DeltaNet instead preserves a learned, channel-wise history of the *evolving fast state* and uses channel-wise readout. These are not equivalent. It is a strong next ablation because it directly tests whether preserving overwritten fast-state information reduces collision/forgetting better than an independent slow KV accumulator.

Required controlled comparison:
1. Keep the current dual-timescale model as a fixed baseline.
2. Add a small recurrent Integral-Delta reference using the published recurrence, first with the current delta rule, then with a GDN-2/KDA-style channel-wise fast update if implementation scope allows.
3. Add a chunkwise reference only after recurrent correctness is established; compare outputs, both states, gradients, chunk continuation and masked query positions.
4. Match hidden width, head count, parameter budget, state bytes and training examples in separate controlled comparisons; report FLOPs, wall time and peak memory rather than only optimizer steps.
5. Stress collisions, overwrites, delayed queries, no-answer and long write histories. Test whether the integral state rescues useful old associations without preserving distractors or stale facts.

The upstream paper's large-model results are external evidence for a promising architecture family, not evidence that a small ZhouyiAI reproduction will inherit those gains. No upstream code has been copied or integrated in this addendum.

### 12.3 Updated next actions

- P0 mask implementation and benchmark wiring: implemented at the code head above; focused tests/compile/benchmark passed.
- P0 full research-branch validation: still pending at time of this addendum; inspect the exact-head run before promotion.
- P1: add Integral DeltaNet as a distinct baseline; reproduce chunkwise Gated DeltaNet/GDN-2 reference; add collision/distractor/no-answer/deletion/temporal task families; compare with state/compute budgets.
- Keep PR #748 Draft and stacked. No merge, default model change, locked-test access or dev/main modification is authorized by these experiments.


## 13. 2026-12-07 implementation addendum: Integral Delta reference

### Research basis

Integral DeltaNet (Oh et al., arXiv:2611.32063, 2026-11-24) maintains a fast delta state and a slower channel-wise integral of the *updated fast state*. Its readout allocates query channels between the fast and integral states. This differs from the current Dual-timescale prototype, whose slow path independently accumulates incoming key/value writes.

- Paper: https://arxiv.org/abs/2611.32063
- Official implementation: https://github.com/junsoo424/Integral-DeltaNet
- Official Gated DeltaNet-2 implementation: https://github.com/NVlabs/GatedDeltaNet-2 (NVIDIA Source Code License-NC; do not copy into this repository without an explicit license decision).

### Repository implementation

Added `prototype/classiang_integral_delta_memory.py` as a small PyTorch recurrent reference, not a port of the upstream Triton/chunkwise kernels. It reuses the repository's normalized-key delta update, integrates the updated fast matrix with per-key-channel gates, and uses per-channel read gates to split the query between fast and integral states. Gate parameterization follows the paper's bounded softplus/exponential form, initialized with a small integration rate and a fast-state-dominant read gate. The fast-state update remains the repository's scalar-decay normalized-key delta rule, not the paper's full KDA/GDN-2 channel-wise update.

Added focused tests for:
- the integral state tracking the updated fast state;
- read-only mask positions preserving both states;
- chunked continuation matching one-shot execution;
- finite gradients through all trainable projections.

The associative-recall benchmark now includes `integral_delta` as a seventh candidate. It uses the same write/query marker contract as the other memory candidates. The exact-head CI must pass before treating this reference as validated; benchmark results must be reported with the same caveats as the existing synthetic task (16 keys, 8 values, three seeds, and no FLOP/state-matched claim).

### Important implementation boundary

This reference intentionally does not claim the upstream chunkwise parallel algorithm, GDN-2's decoupled erase/write update, or the upstream language-model results. The next comparison should first validate recurrence equivalence and state semantics, then add collision/distractor/no-answer tasks, then investigate chunkwise execution. Do not promote this prototype to the default model based on the small synthetic recall benchmark.


## 14. 2026-12-07 gate-initialization correction

A code audit found that the initial Integral reference used bias `-3.0`. Under the paper's parameterization this yields approximately `lambda=0.0474` and `gamma=0.9526`, not the paper's near-`1/1024` slow-path initialization. The reference now uses the analytically inverted bias `log(expm1(-log1p(-1/1024)))`, giving `lambda=1/1024` and `gamma=1-1/1024` at initialization. The focused test now checks those values directly. The fixed-gate collision diagnostic also uses the paper-like initialization by default. All Integral recall results from earlier commits must be treated as pre-correction and rerun before comparing architectures.


## 15. 2026-12-07 GDN-2 fast-state reference

### Mechanism

Added a clean-room PyTorch recurrence based on the published GDN-2 equations. For a state S in R^(K x V), each token first applies per-key-channel decay, then computes a value-axis erase signal from the key multiplied by an independent key-channel erase gate, and finally adds a rank-one key/value update whose value side is controlled by an independent value-channel write gate.

This is materially stronger than the earlier scalar-decay normalized-key Delta reference. The new implementation does not copy FLA/Triton kernels; it is a transparent recurrence used for correctness and controlled mechanism experiments. Query/key vectors are L2-normalized in the projection wrapper. The recurrence itself accepts arbitrary finite query/key vectors.

### Implemented candidates

- CausalGDN2Memory: channel-wise GDN-2-style fast state.
- CausalIntegralGDN2Memory: the same fast update, plus a per-key-channel integral of the updated fast state and a channel-wise fast/slow read split.
- Both support explicit read-only write_mask positions, recurrent state continuation and finite-gradient tests.
- Added both candidates to the learned one-hot recall benchmark and fixed-vector collision benchmark. State scalars are reported separately: GDN-2 K*V, Integral-GDN2 2*K*V.

### Boundaries

This reference is not the upstream chunkwise training kernel, Triton decode kernel, or a full language-model integration. The current learned recall benchmark is still a narrow one-hot task with optimizer steps matched rather than FLOPs. Do not promote these references based on synthetic recall alone. The next validation must inspect exact-head CI, compare the new candidates against the prior scalar Delta/Integral baselines, and sweep Integral gates to determine whether its slow path helps under collisions rather than merely approximating the fast state.


## 16. 2026-12-07 mean-matched GDN-2 channel-gate stress correction

The first channel-gate stress version changed both channel dispersion and the mean gate value. That confounded the reduction in collateral drift with a general reduction in erase/write magnitude. It is superseded by a mean-matched protocol:

- Both key-axis erase and value-axis write profiles are linearly distributed from 0.5 to 1.0, each with mean beta=0.75.
- \`channel_gate_strength\` interpolates from a uniform scalar 0.75 gate to those heterogeneous profiles without changing the mean.
- The matched scalar controls are Delta(beta=0.75) and Integral-Delta(beta=0.75).
- At zero channel dispersion, GDN-2 must numerically match Delta(beta=0.75), and Integral-GDN2 must match Integral-Delta(beta=0.75). These equalities are explicit tests.
- At nonzero dispersion, only channel allocation changes. This isolates distribution effects from aggregate gate strength, though it remains a fixed-vector synthetic mechanism test.

The learned recall benchmark is also increased from three to five seeds (17, 29, 43, 59, 71), because the first three-seed run showed large per-seed variance for GDN-2 and Integral-GDN2. Ranking requires the five-seed result and should retain per-seed dispersion, not only the aggregate mean.


## 17. 2026-12-07 GDN-2 optimizer stability study

The five-seed recall run shows a bimodal training outcome for GDN-2 and Integral-GDN2: several seeds reach near-perfect synthetic recall while others remain near chance, and weak seeds retain much higher training loss. A high mean therefore does not establish a stable mechanism advantage.

Added `prototype/benchmark_classiang_gdn2_optimizer_sensitivity.py` to compare AdamW learning rates 0.003, 0.0015 and 0.00075 over five seeds and both recall scenarios. For each seed/model/scenario, all learning rates receive the same initialization seed and identical generated training/evaluation episodes. The report includes per-seed accuracy, early/late training loss, wall time, and aggregate mean/sample standard deviation.

This is a targeted optimizer-sensitivity experiment, not a full hyperparameter search. It does not vary gate biases, initialization scale, optimizer family or schedule. Do not rank GDN-2 or Integral-GDN2 until seed stability is reported alongside mean accuracy. The experiment is attached to the focused memory CI and does not change any default model or checkpoint.


## 18. 2026-12-07 FLA-inspired decay-gate initialization ablation

The learning-rate sweep artifact (`16048470697`, code head `1957b886d43382ae004aee8305cfa1aba3ac6066`) shows that reducing AdamW LR from 0.003 to 0.0015 or 0.00075 sharply worsens convergence within 300 steps. At LR 0.003, some seeds still converge while others remain near chance. This makes decay-gate parameterization a more informative next variable than further reducing LR.

Added optional `decay_style="fla_lowrank"` to GDN-2 and Integral-GDN2 projection wrappers. It changes only the decay path:
- low-rank projection through `value_dim`;
- per-head `A_log = log(U(1,16))`;
- per-key-channel `dt) sampled log-uniformly in [0.001,0.1] and stored as inverse-softplus `dt_bias`;
- decay `exp(-exp(A_log) * softplus(f_proj(x)+dt_bias))`.

The recurrence and query/key/value, erase/write and output projections remain the repository's implementation. This is a FLA-inspired decay-gate ablation, not a full FLA layer or kernel port. The new five-seed experiment holds LR at 0.003 and reuses each seed's training/evaluation batches across `uniform` and `fla_lowrank` styles, for both GDN-2 and Integral-GDN2. Parameter counts are reported because the low-rank decay projection changes the parameter budget. The default `uniform` path remains unchanged.


## 19. 2026-12-07 paired-initialization correction for decay ablation

The first `fla_lowrank` ablation artifact (`16048587845`, head `4e9c41ba6f75b846b53fe51581b01aa8a796e0ca`) is exploratory only. Equal PRNG seeds did not guarantee equal initialization of non-decay modules because the uniform and low-rank decay modules consume different random tensor shapes during construction.

The corrected ablation now creates one canonical uniform reference per seed and model type, snapshots all shared non-decay module weights, and loads those exact tensors into every decay-style candidate before training:
- query, key and value projections;
- key-axis erase and value-axis write projections;
- output projection and output gate;
- Integral integration and read projections (when applicable);
- classifier head.

Only the decay parameterization/parameters remain different. A regression test checks bit-exact equality of every shared state-dict tensor before the paired experiment. The same dedicated training and evaluation generators are reset per candidate. The prior FLA low-rank metrics must not be used for architecture ranking; the corrected experiment is a fresh run with a new report artifact.
