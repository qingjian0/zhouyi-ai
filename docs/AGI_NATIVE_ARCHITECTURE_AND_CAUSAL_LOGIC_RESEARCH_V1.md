# Zhouyi-AI AGI 原生智能与因果逻辑研究纲领 v1

日期：2026-12-08  
目标仓库：qingjian0/zhouyi-ai  
研发基线：dev  
性质：研究纲领、架构假设与可证伪实验协议；不是已实现能力或 AGI 达成声明。

## 0. 最高目标与声明边界

Zhouyi-AI 的最高研究目标是：建立一种以类象认知、组合并行生成、结构化推理、因果逻辑推理为基础的 AGI 原生智能架构，使其形成自主语言能力、知识学习能力、跨领域泛化能力和受验证约束的自主进化能力；最终在公平、可复现的比较中，超越现有同参数 AI 基础模型。

这里的“超越”是研发目标，不是当前事实。不能用单一任务、单一模型、单一指标或某次合成实验宣称“超越所有模型”。“AGI”也不是一个已被统一定义的单分数标签。本项目必须把目标拆成可操作的能力向量、明确的环境范围、可重复的任务和预注册验收门槛。

至少分开报告四种比较：
1. 参数量匹配：检验参数效率。
2. 训练数据与训练 FLOPs 匹配：检验学习效率，防止数据量或算力造成假优势。
3. 推理 FLOPs、延迟、内存与工具权限匹配：检验运行效率。
4. 能力—成本 Pareto 前沿：比较同等资源下的综合能力，而不是只选对自己有利的单点指标。

“超过现有所有同参数模型”在逻辑上不能由有限实验对无限模型集合证明。可检验表述应为：在预先登记的基线面板、数据版本、参数/训练/推理预算和任务套件上，CPG-EI 在预先指定的关键能力维度取得可重复优势，并在其余维度不出现不可接受退化。

## 1. 现有仓库基线审计

本纲领建立在现有资产之上，不要求推倒重写：
- CPG-EI：动态语义结构、稀疏非相邻高阶组合、并行候选、全局协调、预算约束。
- YiXiang：可学习的状态、关系先验和状态变化算子。
- Classiang：取象、立类、比类、推类、验类、修类及原生模型实现。
- SROK / SymbolGraph / CSG-GCR：结构关系学习、符号图和结构组合推理。
- 原生语言分支：UTF-8 byte LM、因果 GRU 与 Classiang slot workspace。
- #736：对角仿射状态更新与 associative parallel scan 的替代路线原型。
- #733：验证并行 draft token 是否符合因果序列依赖的解码实验。
- #748：内容寻址快速/慢速记忆原型。
- #732：象、数、理的类型化证据与数值执行。

重要命名边界：#733 的“causal-verified decoding”指因果遮罩/自回归依赖约束下的候选验证，不等于因果发现、干预推理或反事实推理。以后文档、指标和代码必须区分“序列因果性（causal mask/order）”与“世界因果性（SCM/intervention/counterfactual）”。

当前主要缺口不是再增加一个独立插件，而是因果结构尚未成为具有明确语义、识别条件、干预算子、反事实执行和独立评测的核心计算能力；同时，原生语言模型的生成塌缩诊断仍需完成，不能把原生架构身份等同于语言能力成立。

## 2. 五大核心机制及其不可混淆的职责

### 2.1 类象认知（Analogy / Structural Mapping）
发现不同对象、领域和任务中的关系保持映射。输出必须包括映射对象、角色对应、适用条件、保留关系、失效条件、证据和反例。表面相似、词向量接近或共享标签均不构成有效类象。

### 2.2 组合并行生成（Combinatorial Parallel Generation）
产生稀疏、非相邻、高阶候选结构和多条推演路径；通过共享中间计算、候选多样性、冲突协调和预算分配降低搜索成本。并行候选数量不是能力指标；必须报告有效候选覆盖、重复率、路径相关性、额外 FLOPs、延迟和最终质量。

### 2.3 结构化推理（Structured Reasoning）
显式表示对象、事件、属性、角色、状态、关系、约束、时间、证据和来源。结构必须可修订、可撤销、可保留多个竞争假设；不能因结构化而强迫模型给未知对象分配确定类别。

### 2.4 因果逻辑推理（Causal + Logical Reasoning）
因果推理负责世界机制、干预效应和反事实；逻辑推理负责形式约束、推导有效性、类型一致性和矛盾检测。两者协作但不可混为一谈：
- 逻辑有效不保证前提符合现实。
- 统计关联不构成因果证明。
- 因果模型的识别结论依赖假设和数据条件。
- 类象映射可以提出因果机制假设，但不能单独证明因果等价。

### 2.5 自主进化（Autonomous Improvement）
系统能够提出问题、发现能力缺口、生成可证伪假设、设计实验、调用受控工具、分析结果、提出模型/知识更新，并通过独立验证后才晋级。模型不得同时充当唯一提案者、唯一裁判和唯一发布审批者。

## 3. 统一认知架构：共享状态，分离语义类型

建议采用一个统一的、版本化的认知状态容器，但对关系语义实行严格类型区分。

### 3.1 统一状态对象

最小状态可表示为：

S_t = (V_t, R_t, M_t, C_t, E_t, B_t, U_t)

- V：对象、属性、事件、变量、行动和观测；
- R：带类型的关系；
- M：机制模型及其版本；
- C：时间、环境、任务、上下文和干预条件；
- E：证据、来源、样本范围、可靠性与反例；
- B：候选、搜索、训练和推理预算；
- U：不确定性、不可识别状态和未知项。

每个对象和关系都保留来源、时间、角色、置信度、有效域与版本。不得把模型分数直接当成概率、证据强度或真值。

### 3.2 关系类型必须分离

至少区分：
- SIMILARITY：表面或统计相似；
- ANALOGY：经验证的关系保持映射；
- COMPOSITION：构成、组合或高阶关系；
- TEMPORAL：先后、持续和时序依赖；
- CAUSAL：机制性因果依赖；
- LOGICAL：蕴含、互斥、约束和证明关系；
- EVIDENTIAL：支持、反驳、来源和观测关系；
- CONSTITUTIVE：组成、定义或实现关系。

禁止把 ANALOGY 自动提升为 CAUSAL，也禁止把 TEMPORAL 自动提升为 CAUSAL。每次类型转换都必须附带可检查的推断规则和证据。

## 4. 因果逻辑计算核心

### 4.1 因果模型对象

因果模型应以结构因果模型（SCM）或适当的动态/循环扩展为语义基础：

M = (U, V, F, P(U), G)

其中 U 是外生变量，V 是内生变量，F 是结构赋值机制，P(U) 是外生变量分布，G 是机制依赖图。对每个内生变量：

X_i := f_i(Pa_i, U_i; C)

这里的父变量、机制函数、噪声项、上下文和时间范围必须显式记录。因果图只是机制模型的一部分，不应以一条 CAUSAL 边代替完整机制。

### 4.2 三层因果能力

1. 观察层：P(Y | X, Z)，描述观察分布。
2. 干预层：P(Y | do(X=x), Z)，描述主动改变机制后的结果。
3. 反事实层：P(Y_x | X=x', Y=y, Z)，在已观察事实下推演另一种可能世界。

反事实计算至少要实现 Abduction → Action → Prediction：
- Abduction：根据事实观测更新外生因素的后验；
- Action：替换被干预变量对应的结构方程；
- Prediction：在保留相关外生状态的反事实世界中计算结果。

### 4.3 可识别性是硬门禁

观察数据一般不能唯一确定所有因果方向。Markov 等价类、潜在混杂、选择偏差、测量误差、非平稳机制和反馈都可能造成不可识别。

因此每个因果结论必须带有识别状态：
- IDENTIFIED：在声明假设下可点识别；
- PARTIALLY_IDENTIFIED：只能得到界限或集合；
- ASSUMPTION_IDENTIFIED：依赖明确、可审查的结构假设；
- NOT_IDENTIFIABLE：现有信息不能区分多个因果模型；
- EMPIRICALLY_UNSUPPORTED：模型可计算，但证据不支持；
- REFUTED：被有效反例或新证据推翻。

当不可识别时，系统应返回等价模型集合、可识别部分、区间或下一步最有信息量的干预建议，而不是编造唯一因果图。

### 4.4 因果候选发现与验证

CPG 可以提出多个候选因果结构，但候选生成与因果认证必须分开：
1. 从观测、文本、时间序列和环境变化提取变量与事件。
2. 生成多个候选 SCM/DAG/动态机制模型。
3. 用条件独立、函数形式、噪声结构、环境不变性和先验约束筛选。
4. 识别 Markov 等价类和潜在混杂风险。
5. 规划区分候选模型的干预或补充观测。
6. 估计干预效应并校准不确定性。
7. 通过反事实、机制不变性和新环境迁移测试。
8. 记录失败模型，不把失败候选静默删除。

如果系统无法实际执行干预，必须区分“已观测干预数据”“文本中描述的干预”“模型模拟的干预”和“真实环境执行的干预”。四者不能互相冒充。

### 4.5 逻辑引擎

逻辑层处理：
- 类型检查与变量作用域；
- 约束满足；
- 演绎规则和证明义务；
- 因果图的 d-separation 等图性质；
- 机制方程一致性；
- 跨候选矛盾；
- 证据前提与结论范围；
- 非单调更新、撤销和冲突共存。

对不完备或互相冲突的证据，优先保留冲突和来源，不强行压成单一真值。概率估计、逻辑证明和来源可靠性分别存储。

## 5. 类象与因果的协作边界

类象模块可发现跨领域候选机制映射，例如领域 A 的状态变量、作用角色和变化机制可能映射到领域 B。它只能提出候选，不直接宣称两领域具有相同因果规律。

每个映射至少检查：
1. 节点/变量角色是否对应；
2. 机制函数形式是否保持或存在可解释变换；
3. 干预语义是否保持；
4. 外生变量和混杂结构是否可迁移；
5. 时间尺度、边界条件和人群/环境是否一致；
6. 映射在新环境和反例上是否成立。

建议把“因果机制迁移”设为比普通关系类比更高的认证等级。类象发现负责提案，因果识别和干预评测负责认证。

## 6. CPG-EI 统一运行闭环

Observe → Ground → Typed State → Analogy / Structure Hypotheses → Sparse Composition → Parallel Proposal → Causal Identification Gate → Logical / Causal Inference → Intervention & Counterfactual Evaluation → Evidence Coordination → Decision / Expression → Feedback → Gated Learning & Structural Evolution

关键回路：
- 因果不可识别 → 保留等价模型并规划信息增益最大的干预；
- 逻辑矛盾 → 回溯前提、证据和结构版本；
- 类象失败 → 拆分映射、缩小有效域或撤销；
- 预算耗尽 → 返回部分结果和未完成证明义务；
- 新证据反驳 → 撤销旧结论并重算依赖它的下游结论；
- 自主更新失败 → 回滚到已验证版本。

## 7. 自主进化的独立验证协议

自主进化必须采用分权闭环：

A. Proposer：生成研究假设、数据需求和候选改动。  
B. Experiment Planner：设计区分假设的实验，预注册指标和停止条件。  
C. Sandbox Runner：在隔离环境运行训练、代码和工具。  
D. Independent Evaluator：读取锁定评测，不接受提案模型修改评测集。  
E. Promotion Gate：仅在多种子、跨任务、预算匹配且无关键回归时允许晋级。  
F. Rollback / Audit：保存模型、数据、代码、配置、证据和失败报告，允许回滚。

自我生成数据必须标记来源和生成器；自我评价不得替代外部标签或真实环境反馈。任何自修改不得直接覆盖唯一稳定模型。在线学习与结构编辑先在影子副本中运行，再经过独立门控。

## 8. 架构候选：不预设单一 backbone

需要并行比较而不是预先指定最终结构：

- A：现有 Classiang GRU + slot workspace；
- B：#736 associative parallel-scan / affine state mixer；
- C：选择性状态空间模型或 Mamba 类结构；
- D：局部精确检索 + 稀疏结构记忆 + 可学习长期记忆；
- E：动态超图/关系消息传递与因果机制模块；
- F：轻量注意力/Transformer 作为检索和强基线；
- G：神经—符号/程序执行路线，承担严格逻辑和机制计算。

合理的最终模型可能是稀疏混合系统，不必是单一层重复堆叠。所有模块是否保留，由相同参数、训练预算、推理预算和任务套件的实验证据决定。

特别警告：
- parallel scan 证明的是某种状态递推可并行计算，不自动证明更强语言建模或因果认知；
- 内容寻址记忆的合成召回优势不自动证明长文本理解优势；
- 动态超图表达高阶关系，不自动证明它学到了因果机制；
- 形式化因果模块可保证在其假设下的计算正确，不自动保证输入变量和结构假设符合现实。

## 9. 研究与基线面板

### 9.1 必须覆盖的对照
- 同参数 Transformer；
- 同参数 GRU/LSTM；
- SSM / parallel-scan 模型；
- 注意力与状态空间混合模型；
- 图/超图神经网络；
- 神经 SCM / 可微因果模型；
- 符号因果推理与程序执行基线；
- 具有工具调用的强模型基线（单独报告外部工具和模型贡献）。

### 9.2 必须分开匹配的资源
- 参数量及可训练参数；
- 训练数据来源、样本曝光次数和去重后 token/byte 数；
- 训练 FLOPs、优化步数和硬件；
- 推理 FLOPs、候选数、搜索预算和工具调用；
- KV/cache/持久记忆内存；
- 延迟、吞吐和能耗。

同参数量不是充分公平条件。至少提供参数匹配和计算预算匹配两套结果。

### 9.3 核心评测
- 语言：NLL/perplexity、真实文本生成、长上下文、提示敏感性、退化检测；
- 类象：关系保持映射、错配拒绝、跨领域迁移；
- 组合：非相邻组合、未见高阶组合、组合 OOD；
- 因果：结构恢复（仅在可识别时）、干预效应误差、反事实误差、机制迁移；
- 组合因果：局部因果量与全局因果量的组合一致性；
- 逻辑：有效性、矛盾检测、证明义务完成率；
- 记忆：精确召回、覆盖、干扰、遗忘、长期检索；
- 自主进化：假设命中率、实验信息增益、独立评测净提升、回归率；
- 资源：质量—FLOPs—延迟—内存 Pareto 前沿。

外部评测起点包括 CCR.GB（观察、干预、反事实及组合因果一致性），并扩展随机生成的 SCM、潜在混杂、非线性机制、动态反馈、环境迁移和真实领域任务。单一 benchmark 不得作为 AGI 结论。

## 10. 最小可证伪实验矩阵

| 实验 | 核心问题 | 必要对照 | 失败判据 |
|---|---|---|---|
| C1 观察等价 | 能否识别并保留等价因果模型？ | DAG/SCM 基线 | 强制输出不可识别方向 |
| C2 干预识别 | 新干预能否区分候选机制？ | 随机/启发式干预 | 信息增益不高于随机 |
| C3 反事实三步 | 能否执行 abduction-action-prediction？ | SCM oracle、神经基线 | 反事实误差或一致性无优势 |
| C4 组合因果 | 能否正确组合局部效应？ | CCR.GB、符号计算 | 复杂路径错误快速上升 |
| C5 因果迁移 | 机制能否跨环境/领域迁移？ | ERM、domain generalization | OOD 最差组无改善 |
| C6 类象因果 | 类象能否提出可验证机制映射？ | 词面相似、随机映射 | 错配先验同样有效或更好 |
| C7 组合效率 | 多路径是否在同预算下提高质量？ | 单路径/beam/search | 增益完全由额外计算解释 |
| C8 自主修订 | 反例能否导致正确局部修订？ | 无修订/全量重训 | 修复局部问题却广泛遗忘 |
| C9 自主进化 | 系统能否提出并验证新机制？ | 人工设计与随机搜索 | 只提高自评或训练集指标 |
| C10 原生语言 | 原生主干是否学到条件化生成？ | 参数匹配 GRU/Transformer | prompt collapse、UNK collapse 或基线更优 |

所有实验使用多个随机种子、来源家族隔离、锁定测试集、预先登记的主指标和失败案例。每项结果绑定 commit、数据摘要、配置、硬件、参数量、训练/推理预算和 artifact。

## 11. 对当前研发的直接影响与优先级

P0：
1. 完成 #744–#751 的语言塌缩根因诊断；先证明原生语言路径能进行稳定的上下文条件化生成。
2. 收敛 #719/#723/#724/#725/#726/#727 主链，形成单一可运行的共享模型与组合推理入口。
3. 建立独立的因果语义类型、SCM 数据结构、识别状态和干预/反事实接口；禁止复用普通超边分数充当因果置信度。
4. 建立 C1–C4 最小合成因果基准，并与 SCM oracle、符号因果程序和参数匹配神经基线比较。

P1：
5. 将 #736 parallel-scan、#748 memory 与 GRU/SSM/attention 进行同预算对照，不因论文热度或架构新颖性直接采用。
6. 将类象映射作为因果候选提案器，开展 C5/C6 机制迁移实验。
7. 接入 CCR.GB 或复现其任务生成器，加入内部一致性和外部有效性审计。
8. 形成自主实验代理与独立评估器的隔离边界。

P2：
9. 在真实文本、多领域知识和可交互环境上扩展因果机制学习。
10. 完成原生语言、结构、因果、记忆、行动与自主进化的联合训练和部署评测。

## 12. 多轮自反驳记录

### 轮次 A：CPG-EI 是否必然优于 Transformer？
反驳：没有理论或实验保证。Transformer 可能从包含干预和反事实信息的文本中学习内部因果模型；受控研究已展示 GPT-style 模型从描述干预的数据中学习线性高斯 SCM 并泛化到未见反事实查询。因此，不能把“预测式训练”简单判为无因果能力，也不能把“显式结构”简单判为更优。
结论：必须与强 Transformer 基线公平竞争；CPG-EI 的价值应体现在样本效率、机制可组合性、可识别性管理、干预泛化或资源效率上。

### 轮次 B：观察数据能否让模型自主发现真实因果？
反驳：一般不能。不同因果图可能对观察数据产生相同分布；潜在混杂和选择偏差会进一步扩大歧义。
结论：系统必须输出等价类、部分识别区间和假设条件，并主动提出区分模型的实验。不能把图结构生成能力当成因果发现成功。

### 轮次 C：类象是否就是因果迁移？
反驳：不是。两个系统可能具有相似的拓扑关系，却有不同的结构方程、干预语义、混杂变量和边界条件。
结论：类象只产生映射假设；因果迁移必须通过机制保持、干预响应和新环境测试。

### 轮次 D：并行是否意味着更高智能？
反驳：并行可能只是昂贵的候选枚举；多个候选还可能共享错误来源。
结论：必须按相同推理 FLOPs 比较，报告候选多样性、相关性、覆盖和单位计算增益。

### 轮次 E：自我进化能否自己证明自己进步？
反驳：不能。自生成数据、自评奖励和自改基准容易产生评价泄漏与奖励投机。
结论：提案、执行、评测和晋级必须分权；锁定测试与回滚权不由被评估模型控制。

### 轮次 F：是否必须完全抛弃 Transformer？
反驳：不应把架构纯洁性当作目标。若某些注意力/检索模块在相同预算下显著提高精确召回或语言质量，强行移除只会降低系统能力。
结论：目标是原生认知能力和计算机制的自主性，不是禁止任何已知算子。Transformer 可作为可替换组件、教师和基线，贡献必须单独计量。

## 13. 现阶段结论

当前最合理的方向不是立即宣布一种新 backbone，也不是先堆叠所有认知模块，而是建立一个有严格语义类型和验证门禁的统一认知状态：

- 类象提出结构映射；
- CPG 生成并协调候选；
- 结构推理维护对象、关系和约束；
- 因果核心维护机制、识别、干预和反事实；
- 逻辑核心检查形式有效性；
- 记忆保存可追溯经验；
- 自主进化提出实验并在独立门控后更新模型。

最关键的研发顺序是：**先修复原生语言条件化能力，同时建立因果识别与反事实最小闭环；再将类象、组合并行和自主进化接入同一模型，并通过同预算、跨环境实验决定最终架构。**

这份纲领允许任何模块、包括 CPG-EI 当前实现本身，被实验推翻、替换或删除。最终目标高于现有代码资产。

## 14. 关键相关研究

1. Maasch et al. (ICML 2025), *Compositional Causal Reasoning Evaluation in Language Models*：组合因果推理评测、因果量组合一致性和 CCR.GB。  
   https://proceedings.mlr.press/v267/maasch25a.html
2. Butkus & Kriegeskorte (NeurIPS 2025), *Causal Discovery and Inference through Next-Token Prediction*：受控实验显示预测目标也可能诱导内部 SCM 表征及反事实推理，反驳“预测训练必然只能学相关性”的简单论断。  
   https://papers.nips.cc/paper_files/paper/2025/file/6291ca1d98c37d12db760ec0c1f6cb25-Paper-Conference.pdf
3. Yu et al. (NeurIPS 2024), *Structured Learning of Compositional Sequential Interventions*：结构化干预组合与未见干预组合泛化。  
   https://proceedings.neurips.cc/paper_files/paper/2024/hash/d10c7e24c96db4b222688efd11b02940-Abstract-Conference.html
4. Huber (2024), *An introduction to causal discovery*：d-separation、faithfulness、Markov equivalence、back-door/front-door 和识别假设。  
   https://link.springer.com/article/10.1186/s41937-024-00131-4
5. Dao & Gu (ICML 2024), *Transformers are SSMs*：SSM 与 attention 的结构联系及 Mamba-2 的并行算法启示。  
   https://proceedings.mlr.press/v235/dao24a.html
6. Behrouz et al. (NeurIPS 2025), *Titans: Learning to Memorize at Test Time*：可学习的长期记忆、测试时记忆更新和并行训练路线。  
   https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html

以上文献是对照和启发，不是对 Zhouyi-AI 方案有效性的证明。


## 15. 轮次 G：用仓库中的真实实验结果反驳当前研发假设

本轮进一步审阅 #733、#738、#744、#748 的完整 PR 记录，并检查 E01/E02 既有研究的 claim boundary。结果表明，项目已经有若干必须影响架构决策的负面证据，不能只引用成功的 CI 和训练损失。

### G1. 并行解码：正确性成立，不等于性能成立

#733 的 verified-parallel decoder 能保证 greedy 输出与 serial greedy 完全一致，但已报告的训练 checkpoint 配对基准仍然慢于串行：

| Cohort | Block 2 speed ratio | Block 4 speed ratio |
|---|---:|---:|
| CC0-1.0 | 0.875× | 0.813× |
| CC-BY-SA-4.0 | 0.925× | 0.863× |

所以该机制目前证明了“并行草稿可被因果序列校验并保持输出等价”，没有证明吞吐提升。它不得晋级为默认解码器。下一步必须解释低接受率、验证成本和块长之间的关系；若在相同质量和硬件上无法超过串行，就保留为正确性参考实现而非主干能力。

### G2. 递归深度：NLL 下降不代表学会语言

#738 的两种许可隔离语料中，增加共享递归深度确实改善了小规模验证集 next-byte NLL。但无约束生成在各深度均为 0/3 UTF-8 有效输出，并出现严重重复/塌缩；强制 UTF-8 合法后虽然输出格式有效，内容仍有明显乱码和重复。

因此，递归深度监督目前只证明优化目标可以在小样本上改善，不证明模型具有语言语义、提示条件化或有效生成能力。不得将其当作语言模型可用性的证据。

### G3. Prefix-only 训练：训练/推理对齐修正仍未解决塌缩

#744 的 prefix-only 训练候选在初始报告中：
- depth-3 NLL 为 9.132 bits/codepoint；
- previous-codepoint Bigram 基线为 7.247；
- Top-1 为 10.18%，低于 Bigram 的 19.07%；
- 12 个开发提示只有 1 种生成结果，且输出后缀全部为 UNK。

后续统一 PAD/BOS/EOS 输出词表掩码后，已知字符目标的 depth-3 Top-1 只有 0.1633%，预测 UNK 的比例为 97.03%；24 个完全词表内提示仍只有一个 Top-1 类别，平均提示分布 JSD 为 0.000558 nats。说明 OOV 不是唯一原因，深层预测头存在严重类别塌缩。

#750 的数据曝光匹配审计与 #751 的约 63k 参数 GRU 对照是必要的诊断，但在读取它们的完整精确头报告前，不能声称根因已经定位或 Classiang 已胜过 GRU。

### G4. 记忆：合成召回有效，不等于通用长期记忆

#748 的 16-key / 8-value one-hot 任务中，共享 QKV 双时间尺度记忆在三种子合成对照中取得较高召回；但训练步数匹配不等于 FLOPs、参数、状态容量匹配。准确率随写入次数增加而下降，且连续键、语义检索、长文本、跨会话、多跳记忆尚未得到证明。

因此，当前结论仅为：该机制值得继续作为快速记忆候选研究；不应将其并入主模型默认路径，也不能替代 SymbolGraph、ZPCM/M2 的结构知识与持久证据能力。

### G5. 结构自组织：现有合成结果不能证明自主发现超边

对既有 E01/E02 实验的 claim-boundary 审计显示：
- E01-C 的高 exact-match 是有限二元属性合成任务中的组合 OOD，不是开放世界语义泛化；
- E02-A/B 的“动态创建”实质是验证集在固定 pairwise 与 third-order 特征模型间进行选择，并非推理时自主创建/删除超边；
- E02-C 的生命周期原型由外部 evaluator 提供 proposal 和验证增益；
- E02-D 是在预定义有限规则族中的符号枚举求解。

因此当前成果证明了部分高阶表示和生命周期状态机的可行性，但尚未证明模型能自主从新观测中发现关系、提出超边、验证其预测增益并在未见规则族上泛化。

### G6. 本轮架构决策

这些负面结果导出四个具体决定：
1. 语言条件化生成是当前模型主线的 P0 阻塞项；在塌缩修复前，不继续扩大联合模型复杂度。
2. “并行”按端到端 wall-clock、FLOPs 和质量评估；若比串行慢，不得因并行结构漂亮而保留为默认。
3. 记忆和结构自组织先维持可选研究分支；必须通过语义级、长程、跨域和多种子验证再集成。
4. 新增因果逻辑核心不能再使用合成成功或普通超边创建记录来宣称因果发现；必须通过识别状态、干预、反事实和组合因果评测。



## 16. 轮次 H：替代架构挑战与 AGI 闭环补全

### H1. 显式因果模块是否一定优于预测式模型？

反驳：不一定。NeurIPS 2025 的受控研究展示了 GPT-style Transformer 仅通过 next-token 训练，也可能从包含干预描述的数据中恢复受限 SCM，并对未见反事实查询泛化。这不证明普通 LLM 已具备通用因果能力，但足以推翻“预测目标必然只能学习相关性”的绝对论断。

架构决策：CPG-EI 必须证明显式 SCM 表示带来可测优势，例如更高样本效率、更强组合因果一致性、更可靠的不可识别拒绝、更低干预规划成本或更稳定的跨环境迁移。不能把“有显式因果图”本身当作优势。

### H2. 现有 GRU 是否是最好的原生时间计算核心？

反驳：不是。#736 已提出 associative parallel scan；SSM/Mamba-2 展示了状态空间递推与 attention 之间的结构联系，并通过硬件友好的矩阵计算取得有竞争力的语言建模效率。#736 的简单仿射 scan 仍须与优化后的 SSM、GRU、attention 和混合模型比较，不能把渐近扫描深度直接当作实际加速。

架构决策：保留 GRU 为控制基线；并行 scan、选择性 SSM 和局部注意力作为候选。以训练吞吐、解码吞吐、质量、长上下文、状态容量和硬件内核成熟度共同决策。

### H3. 当前记忆模块是否足以支持 AGI？

反驳：不足。#748 的小型合成召回不能代表跨会话语义记忆、程序性记忆、世界状态记忆或长期目标保持。NeurIPS 2025 的 Titans 将短期精确上下文、可学习长期记忆和持久任务参数区分，并展示了另一条测试时学习记忆路线。

架构决策：记忆至少区分工作状态、事件/情景记忆、语义/因果机制记忆、程序/技能记忆和持久证据。它们可以共享检索接口，但不能把一个递归 hidden state 或一个 associative memory 当作全部记忆。

### H4. 只有文本推理是否足以称为 AGI 原生架构？

反驳：不够。仅有文本输入输出无法完整验证主动观察、行动、目标保持、环境反馈、实验设计和行动后果学习。因果发现尤其需要能够区分“文本中描述的干预”与“系统实际执行的干预”。

架构决策：增加 Action / Environment Interface 作为研究必需项：状态观测、动作候选、成本/风险约束、动作执行回执、结果观测和因果更新。可先用可复现模拟环境和工具沙箱，再扩展真实多模态环境。没有执行权限时，系统必须标记为模拟干预或文本证据，不得伪称真实实验。

### H5. 候选原生核心：Causal-Structural Workspace（研究假设，不是定案）

可研究一个共享的因果—结构工作空间 CSW：
- Latent state：连续状态表示环境、对象和事件；
- Typed structure：显式对象、变量、角色、关系和逻辑约束；
- Mechanism store：版本化结构方程、外生因素、有效域和识别状态；
- Analogy/composition proposer：提出机制映射和稀疏组合候选；
- Causal executor：执行观察、干预、反事实和动态滚动预测；
- Logic verifier：检查类型、约束、推导和机制一致性；
- Active experiment planner：选择区分竞争模型的信息增益最大动作；
- Memory manager：分层管理工作、情景、语义、因果和程序记忆；
- Language/action interface：把认知结果转为语言或可执行动作。

这不是要求把所有模块堆成一个巨型模型。研究重点是：共享状态与可微学习是否能同显式可执行机制、逻辑验证和主动实验形成稳定闭环；若模块化混合优于端到端单体，就应保留混合结构。

### H6. 新增 AGI 能力验收

在原有语言、类象、组合、因果、逻辑、记忆和自主进化指标外，增加：
- Goal persistence：长任务中保持目标与约束；
- Active perception：主动选择观测以减少不确定性；
- Action-conditioned prediction：预测动作导致的状态变化；
- Planning：多步行动、资源与风险约束；
- Recovery：失败检测、计划修订和安全回滚；
- Transfer：跨任务复用机制与技能；
- Continual learning：学习新任务且控制旧能力遗忘；
- Calibration：对未知、不可识别和超预算任务正确拒绝。

AGI 评测应采用多任务环境和持续任务组合，不以单轮问答分数代替。语言能力仍重要，但它只是系统能力向量的一部分。


## 17. 轮次 I：2026 年末因果推理新证据，修正评测设计

本轮补充检索到 2026 年 10 月至 12 月的新工作。它们揭示了此前评测设计遗漏的关键问题：因果能力不能只按“答对/答错”聚合；模型可能会预测状态，却不会在新证据到来后正确更新信念；模型可能能处理显式规则，却无法从自然叙事中恢复同一机制；流畅反事实解释也可能掩盖因果拓扑断裂。

### I1. CausalPrism：因果推理必须拆成可定位的原语

Feng & Rudzicz, *CausalPrism: Component-Level Evaluation of Intervention-Based Causal Reasoning in Large Language Models*, Findings of EMNLP 2026，提出四个评测原语：
- Causal Prior：基于已有知识/先验判断因果结构；
- Forward State Tracing：沿给定机制追踪干预后的状态；
- Belief Updating：在新证据出现后修正对因果状态的信念；
- Agency Sensitivity：识别行动者/主动干预语义变化，避免把被动事件与主动干预混淆。

其 14 个模型评测中，Belief Updating 是主要瓶颈；最优模型在该项也只有 0.613 accuracy，GPT-5.2 为 0.531、GPT-5-mini 为 0.517。该结果说明单一“因果推理总分”会掩盖不同机制的失效位置。

**对 Zhouyi-AI 的修正：** C1-C10 需要拆分原语分数，至少独立报告 prior、state tracing、belief updating、agency sensitivity；每个机制分别做错误归因。尤其要增加“证据更新”任务：模型先对机制作出概率判断，再接收新观测/干预证据，评估 posterior update 的方向、幅度和校准，而不是只检查最终答案。

### I2. WhatIfBench：反事实解释需要评估过程图，而非只比最终文本

Wang et al., *The Illusion of What If: Evaluating the Breakdown of Counterfactual Reasoning in LLMs*, Findings of EMNLP 2026，提出 WhatIfBench：220 个跨 STEM、人文社科和混合领域的开放式长程反事实问题，并把回答转换为事件、状态和机制组成的语义因果图，再同时评价图过程有效性和解释充分性。其六个前沿模型中最高最终分数为 64.62%；错误包括因果缺口、前提漂移和拓扑碎片化。

**对 Zhouyi-AI 的修正：**
1. 评测对象必须包括完整事件/机制图及其来源，不只评分最终自然语言。
2. 每条因果边都要能追溯到前提、观测或明确假设。
3. 对长程推理检查中间变量是否丢失、机制是否被替换、因果方向是否漂移。
4. 把“前提漂移”和“拓扑碎片化”作为独立失败标签。
5. 对开放式回答允许多个合理结果，但要求其机制图满足约束。

### I3. CausalNarrative：规则理解不等于自然叙事中的因果理解

Deng et al., *CausalNarrative: Benchmarking Counterfactual Reasoning in Large Language Models with Corresponding Rules and Narratives*（2026-12-04 arXiv 预印本），构造 1,000 个 SCM 问题，每个问题包含显式规则和对应叙事表达。报告中，受测模型在显式规则形式的平均准确率为 97.38%，而对应叙事只有 32.46%；扩展规则文本则达到 97.01%。

这揭示了一个极其重要的表示鸿沟：模型可能已经掌握规则执行，却无法从自然语言叙事中稳定抽取同一规则；也可能在叙事理解时把“可能原因”“已观察事实”“反事实假设”混成一个状态。

**对 Zhouyi-AI 的修正：** 建立 paired representation benchmark。同一 SCM 生成：
- 结构方程/规则表示；
- 简洁自然语言；
- 长叙事；
- 含干扰信息的叙事；
- 多主体行动叙事；
- 有冲突证据和未知变量的叙事。

要求模型在所有表示下恢复等价机制，并报告 Rule-to-Graph、Narrative-to-Graph、Graph-to-Counterfactual 三段误差。不能只训练模型读标准化因果图，否则会得到脆弱的“形式化输入专用系统”。

### I4. InterveneBench：因果推理还包含研究设计能力

InterveneBench 基于 744 篇同行评审社会科学研究，要求模型面对真实政策干预场景，判断识别假设、设计研究和处理上下文，而不是给定 SCM 后直接计算。

**对 Zhouyi-AI 的修正：** 增加真实研究设计层：定义目标总体、处理变量、结果变量、混杂、选择偏差、识别策略、估计量、稳健性与外部有效性。真实世界证据和合成 oracle 评测必须分开；对缺少数据支持的因果主张应明确报告“无法识别”，不能从常识补齐。

### I5. 新的因果能力分解矩阵

| 原语/阶段 | 输入 | 必须输出 | 典型失败 |
|---|---|---|---|
| Causal Prior | 领域知识、上下文 | 候选机制及置信度 | 先验偏见、过度拒绝 |
| Narrative Grounding | 叙事、时间线、行动者 | 带来源的变量/事件/关系 | 前提漂移、角色混淆 |
| Forward State Tracing | SCM + do(X) | 干预后状态 | 状态传播错误 |
| Belief Updating | 先验 + 新证据 | 后验机制/概率更新 | 不更新、过度更新 |
| Agency Sensitivity | 被动事件/主动行动对照 | 行动者与干预语义 | 把观察当干预 |
| Abduction | 事实观测 | 外生因素后验 | 忽略共同原因 |
| Counterfactual Action | 事实 + 替代干预 | 修改后的机制模型 | 错误替换方程 |
| Counterfactual Prediction | 修改模型 + 保持外生状态 | 反事实结果分布 | 重采样外生因素 |
| Causal Composition | 局部效应/路径 | 全局因果量 | 组合不一致 |
| Research Design | 真实研究问题 | 识别策略与假设 | 无识别条件仍给点估计 |

### I6. 关键实验设计修订

每个合成 SCM 必须自动生成语义等价的规则、图和叙事版本，并用精确枚举器作为 oracle。测试集按生成器种子、机制族和叙事模板家族隔离，避免模板泄漏。

报告以下分数：
- Rule SCM recovery；
- Narrative SCM recovery；
- Intervention state-tracing；
- Evidence-conditioned belief update；
- Abduction accuracy；
- Counterfactual individual outcome；
- Counterfactual distribution calibration；
- Long-horizon topology preservation；
- Agency sensitivity；
- Cross-domain mechanism transfer。

关键消融：
1. 去掉类象映射；
2. 去掉 CPG 候选组合；
3. 去掉显式 SCM 执行；
4. 去掉逻辑验证；
5. 去掉证据来源追踪；
6. 去掉主动实验规划；
7. 只给规则、不提供叙事；
8. 只给叙事、不提供规则。

这将直接回答：Zhouyi-AI 的优势来自类象、组合、因果执行、语言抽取还是额外计算预算，而不是把所有改进都归功于整个架构。

## 18. 轮次 J：把“统一认知”转成最小可运行的计算契约

为避免继续停留在宏观架构图，规定一个最小可运行因果认知循环。每一步必须有机器可检查的输入、输出和失败状态：

1. Parse：从文本/观测抽取事件、变量、行动者、时间、证据跨度。
2. Ground：把自然语言实体绑定到变量，不确定时保留多个绑定。
3. Build candidates：生成多个候选机制图，显式标记来源是文本、先验、数据还是模型假设。
4. Type-check：区分 OBSERVATION、ACTION、INTERVENTION、COUNTERFACTUAL、CAUSAL_MECHANISM 和 LOGICAL_CONSTRAINT。
5. Identify：检查目标因果量是否可识别，给出假设和不可识别原因。
6. Execute：在可执行 SCM 上运行观察、干预或反事实查询。
7. Update：接收新证据后更新候选模型权重，不能静默覆写旧模型。
8. Verify：使用独立枚举器/求解器检查数值、图一致性和反事实语义。
9. Explain：生成结论、适用域、识别状态、证据来源和未解决问题。
10. Learn：仅把通过外部验证的机制/错误案例送入训练或记忆晋级流程。

### 18.1 统一任务记录字段

每条任务记录至少包含：
- task_id、generator_version、seed；
- input_representation 与 source_spans；
- variables、events、agents、time_order；
- candidate_models、model_provenance；
- query_type（OBSERVE / INTERVENE / COUNTERFACTUAL）；
- identification_status、assumptions；
- predicted_distribution、oracle_distribution；
- evidence_update_before_after；
- causal_graph_before_after；
- verifier_result、failure_tags；
- compute_budget、latency、model_checkpoint。

### 18.2 不允许的捷径

- 不能把文本中的“导致”字样直接转成 CAUSAL 边；
- 不能把时间先后直接转成因果；
- 不能把模型自报的 confidence 当成校准概率；
- 不能把模拟 do(X) 说成现实世界已执行的实验；
- 不能在反事实世界重新独立采样外生变量来冒充同一个体反事实；
- 不能只比较最终答案而忽略机制图和中间状态；
- 不能用规则格式高分掩盖自然叙事解析失败；
- 不能把新证据后的答案变化一概视为进步，必须检查更新方向和校准。

## 19. 轮次 K：当前最优研发顺序的再次修正

根据上述新证据，因果研发不应先写一个完整的“因果推理模块”，而应先做最小闭环，并按错误传播顺序逐层验证：

P0-A：Narrative Grounding。解决自然语言叙事到事件/变量/行动者/时间结构的忠实抽取；先以 paired rule/narrative 任务测量表示鸿沟。

P0-B：Exact SCM Executor。实现无歧义的观察、干预、反事实三类语义及精确枚举 oracle。执行器先作为独立可信计算内核，不要求神经模型先学会所有数学运算。

P0-C：Belief Update + Identifiability。候选模型集合、证据更新、可识别状态与主动区分实验。这是 CausalPrism 指出的关键短板。

P0-D：Counterfactual Provenance。反事实计算必须保留事实世界中的外生因素后验，并检查事件图是否漂移。

P1：将类象映射与 CPG 组合候选接入上述接口，开展消融和预算匹配实验。

P2：接入行动环境、真实研究设计和自主进化。任何真实行动都必须记录权限、执行回执和环境结果。

当前结论：**最优先的原生因果突破点不是增加更多因果标签，而是把“叙事忠实落地 → 竞争机制保留 → 证据更新 → 可识别性判断 → 精确干预/反事实执行 → 独立验证”做成一个端到端闭环。**

## 20. 本轮新增参考研究

1. Feng & Rudzicz (2026), *CausalPrism: Component-Level Evaluation of Intervention-Based Causal Reasoning in Large Language Models*, Findings of EMNLP 2026. https://aclanthology.org/2026.findings-emnlp.1294/
2. Wang et al. (2026), *The Illusion of What If: Evaluating the Breakdown of Counterfactual Reasoning in LLMs*, Findings of EMNLP 2026. https://aclanthology.org/2026.findings-emnlp.807/
3. Deng, Yang & Li (2026-12-04), *CausalNarrative: Benchmarking Counterfactual Reasoning in Large Language Models with Corresponding Rules and Narratives*, arXiv:2612.07472. https://arxiv.org/abs/2612.07472
4. Shi et al. (2026), *InterveneBench: Benchmarking LLMs for Intervention Reasoning and Causal Study Design in Real Social Systems*, arXiv:2603.15542. https://arxiv.org/abs/2603.15542
5. Maasch et al. (ICML 2025), *Compositional Causal Reasoning Evaluation in Language Models*. https://proceedings.mlr.press/v267/maasch25a.html
6. Vashishtha et al. (ICLR 2026), *Executable Counterfactuals: Improving LLMs' Causal Reasoning Through Code*. https://openreview.net/pdf?id=Lm46gJA0q8


## 21. 轮次 L：把“未知”从置信度问题提升为严格语义

对 CausalNarrative 的方法部分进一步审查后，发现一个必须写入 Zhouyi-AI 语义系统的区分：**UNKNOWN 不等于模型不确定、低置信度或拒绝回答。**

在该研究的有限 Boolean SCM 中，作者枚举与事实观测和诊断证据兼容的所有外生状态。若所有兼容状态在反事实干预下都产生正结果，答案为 YES；若全部产生负结果，答案为 NO；若兼容状态中同时存在正、负结果，答案为 UNKNOWN。UNKNOWN 是由已知证据和机制所决定的逻辑不可判定/部分识别状态，而不是模型主观信心不足。

### L1. Zhouyi-AI 必须区分四种状态

1. DETERMINATE_TRUE：所有与前提兼容的模型/状态均支持命题。
2. DETERMINATE_FALSE：所有与前提兼容的模型/状态均否定命题。
3. EVIDENCE_UNDERDETERMINED：当前证据允许多个结果，不能推出唯一答案。
4. MODEL_UNCERTAIN：模型对变量、机制、概率或参数的估计本身存在不确定性。

还必须单独表示：
- NOT_IDENTIFIABLE：目标因果量不能由当前观测分布和假设唯一识别；
- OUT_OF_SCOPE：问题超出已声明模型的有效域；
- COMPUTATION_INCOMPLETE：预算或执行失败，尚未完成计算。

这些状态不能合并成一个 confidence 数值。尤其不能把 EVIDENCE_UNDERDETERMINED 误判为模型能力不足，也不能把 MODEL_UNCERTAIN 包装成逻辑 UNKNOWN。

### L2. 证据必要性与冗余性测试

对同一机制和事实观察，自动生成配对问题：
- Full Evidence：全部诊断证据；
- Critical Removed：移除必要证据；
- Redundant Added：加入不改变可识别结论的冗余证据；
- Factual Removed：移除事实结果观察；
- Distractor Added：加入无关或易误导证据。

预期行为不是“答案永远不变”，而是严格符合证据语义：
- 移除必要证据时，确定结论可以退化为 EVIDENCE_UNDERDETERMINED；
- 加入真正冗余证据时，结论应保持；
- 移除事实观察后，反事实个体推理可能无法完成；
- 加入干扰信息时，机制和结论不得无依据漂移。

### L3. 兼容状态集合是反事实计算的核心中间量

给定事实世界证据 e 和观测 o，定义：

Ω(e,o) = {u : factual_model(u) satisfies (e,o)}

对干预 x'，在每一个兼容外生状态 u 上执行同一结构方程的反事实世界：

Y_cf(u) = Y_{do(X=x')}(u)

输出必须保留：
- |Ω|：兼容状态数量；
- 正结果状态数；
- 负结果状态数；
- 结果集合/分布；
- 证据移除前后的状态集变化；
- 结论是否由全部兼容状态共同蕴含。

如果 P(U) 已知且可信，可进一步报告加权概率；若没有可信的外生分布，不得把兼容状态的简单计数比例冒充现实概率。此时应优先输出集合识别结论。

### L4. 新增验收门槛

- 同一问题在规则和叙事表达下必须保留正确结论；
- Yes/No/Unknown 三元组必须全部正确，不能只依靠多数类；
- 任何必要证据移除都必须触发预期的可判定性变化；
- 冗余证据不得改变结论；
- 反事实计算必须保持同一外生状态，不得在反事实世界重抽样；
- 模型信心与逻辑可判定性分别计分；
- 对 UNKNOWN 的理由必须能指出至少两个与现有证据兼容、但反事实结果不同的状态/模型，或给出等价的形式化证明。

这一语义区分对 AGI 尤其重要：真正可靠的智能不仅要知道自己不知道，还必须知道是“证据本身不足”“模型参数不确定”“因果不可识别”还是“计算尚未完成”。


## 22. 轮次 M：首个可执行因果语义内核（研究原型）

已在本研究分支新增独立原型：`research/causal_oracle/`。

### 当前实现

- 有限、无环、确定性 Boolean SCM；
- 显式结构方程 truth table；
- 拓扑顺序执行；
- `do(X=x)` 替换目标变量的结构方程，而非简单覆盖观测标签；
- 通过枚举外生状态执行 Abduction；
- 反事实阶段对每个兼容外生状态保持同一 latent state，再执行 Action 与 Prediction；
- 根据所有兼容状态的结果集合区分 DETERMINATE_TRUE、DETERMINATE_FALSE 和 EVIDENCE_UNDERDETERMINED；
- 对循环结构、非法干预、不一致事实证据和非法输入显式报错。

### 本地验证

使用 Python 标准库 unittest 执行 7 项测试，全部通过：
1. 干预替换结构方程；
2. 反事实保持同一外生状态；
3. 多个兼容外生状态产生 UNKNOWN；
4. 移除必要证据使确定结论退化为 UNKNOWN；
5. 不一致事实证据单独报错，不混同 UNKNOWN；
6. 循环结构拒绝；
7. 非法干预拒绝。

### 严格边界

这只是有限 SCM 的精确语义 oracle，不是因果发现器，不从观察数据自动识别 DAG，不估计真实概率，也不支持连续变量、随机结构方程、动态反馈或潜在变量自动发现。枚举状态数量不是现实世界概率。它的用途是作为后续神经模型、叙事解析和组合因果模块的可信执行/测试基准。

下一步应在此 oracle 上增加自动 SCM/叙事配对生成、Yes/No/Unknown 证据三元组、规则与叙事双表示、证据更新测试，再与现有 Classiang、GRU、Transformer 及神经因果模型进行同预算比较。


## 23. 轮次 N：主动实验研究的反证与预算决策修正（2026-12-08）

### N1. 新证据：实验设计是自主因果发现的主要故障点

Liu et al., *Causal Discovery Bench: Can LLMs Autonomously Conduct Effective Experiments?*（2026-10-13，arXiv:2611.09934）在可交互 SCM 沙箱中评估 13 个模型、3,802 个实验过程。作者报告，归因错误中 94.5% 来自实验设计不足，而非给定证据后的因果推断。增加预算可以提高图恢复成功率，但模型仍常常没有正确隔离变量；一个五步控制流程可以诱导受测模型进行受控实验，但没有消除最终性能差距。

这说明“能根据候选模型选一个最大区分度的动作”远远不够。自主实验至少需要：
- 明确实验目标：区分父变量、方向、直接效应、总效应，不能混为一谈；
- 受控变量集：识别需要固定/随机化的协变量，避免把总效应误当直接效应；
- 样本量与统计功效：在噪声、异质性和预算约束下决定是否值得执行；
- 顺序决策：根据前一轮数据更新候选模型，再决定下一轮，而不是预先列出固定实验；
- 证据充分性门槛：证据不足时不提前提交唯一 DAG；
- 冲突处理：新证据与旧证据冲突时检查样本、干预执行、模型假设和测量过程；
- 停止规则：达到可识别目标、预算耗尽或剩余候选在当前可用动作下不可区分时停止，并报告具体原因。

### N2. 新证据：预算、统计功效和可识别性必须分开计分

Deb et al., *Active Causal Discovery Benchmark: Evaluating LLM Agents Under Budgeted Interventions*（2026-09-16，arXiv:2609.31675）把 skeleton recovery、DAG orientation 和 intervention efficiency 分开评分。该基准中，PC + greedy active 是报告的最佳非 oracle 方法（directed F1 42.7%），原始主动 LLM 结果较低；同时随机 DAG 在密集图上的基线可达到 23.6% directed F1，说明不校准图密度会造成虚假的性能优势。

该结果也有明确限制：当前 ACDB v0 假设线性高斯、因果充分性、faithfulness 和完美硬干预，不能代表潜在混杂、非线性或现实干预噪声。它适合作为受控基线，不是开放世界因果发现的终局标准。

### N3. 对当前 active_experiment 原型的自我反驳

当前 `active_experiment.py` 已增加调用者提供的实验成本和硬预算，并报告：
- worst-case remaining：最坏结果下仍兼容的候选模型数；
- best-case remaining：最好结果下仍兼容的候选模型数；
- worst-case elimination：无论结果如何都能保证淘汰的模型数；
- best-case elimination：至少一种结果可淘汰的模型数；
- elimination per cost：最坏情况保证淘汰数除以声明成本。

但它仍是有限确定性模型集合上的 minimax 选择器，不是贝叶斯实验设计器。它不估计结果概率、不计算统计功效、不确定样本量、不模拟连续噪声、不保证真实世界的识别性，也不自动发现实验变量控制集。特别是，当一个实验只有在某种结果下才有信息时，worst-case elimination 可能为零而 best-case elimination 大于零；系统必须同时报告二者，不能将其错误解释为“实验完全无价值”。

### N4. 研发决策修订

1. 保留当前 Boolean minimax 选择器作为语义正确性和候选集区分的最小单元测试，不将其命名为完整主动因果发现。
2. 下一阶段建立带样本量、噪声、测量误差、处理分配和成本的线性高斯实验沙箱；对照 PC、PC + greedy active、随机干预和简单统计策略。
3. 在每个实验步骤后更新 belief set，并重新生成下一轮实验；同时记录每轮的候选集、动作、样本量、成本、结果和剩余可识别性。
4. 增加 direct-parent vs ancestor、direct effect vs total effect、混杂控制、碰撞变量、统计功效不足和预算耗尽等成对反例。
5. 预注册停止条件：点识别、部分识别、候选不可区分、证据冲突、预算耗尽、样本功效不足必须有不同终止标签。
6. 将“实验选择质量”与“因果估计质量”独立报告，避免模型在解释正确但实验设计错误时仍获得高分。

### N5. 参考来源

- Liu et al. (2026), *Causal Discovery Bench: Can LLMs Autonomously Conduct Effective Experiments?* https://arxiv.org/abs/2611.09934
- Deb et al. (2026), *Active Causal Discovery Benchmark: Evaluating LLM Agents Under Budgeted Interventions*. https://arxiv.org/abs/2609.31675
- Feng & Rudzicz (2026), *CausalPrism*. https://aclanthology.org/2026.findings-emnlp.1294/
- Wang et al. (2026), *The Illusion of What If*. https://aclanthology.org/2026.findings-emnlp.807/

这些结果用于修正实验协议，不构成 Zhouyi-AI 已具备主动因果发现能力的证据。


### N6. 当前候选实验集的停止诊断

原型新增 `diagnose_experiment_set(...)`，明确区分：
- `NO_CANDIDATE_EXPERIMENTS`：没有提供候选动作；
- `NO_FEASIBLE_EXPERIMENT`：当前预算下没有可执行动作；
- `NO_DISCRIMINATING_EXPERIMENT`：给定动作集合中的所有动作都不能区分当前候选模型；
- `OUTCOME_CONDITIONAL_INFORMATION`：至少一种结果可以缩小候选集，但不能保证每种结果都带来信息；
- `ROBUST_DISCRIMINATION_AVAILABLE`：至少一个动作在所有可能结果下都能排除部分候选。

最后两种状态尤其重要：最坏情况信息增益为零，不等于每个可能结果都没有信息；而当前动作集不能区分候选，也不等于全局 NOT_IDENTIFIABLE。停止标签只描述当前候选模型、当前候选动作和当前预算，不得外推成真实世界的不可识别证明。


## 24. 轮次 O：世界模型、语言模型、记忆与状态计算的架构再审查

### O1. 自我反驳：显式 SCM 不能承担全部世界建模

V-JEPA 2（Assran et al., 2025）展示了从大规模视频观察学习潜在世界状态，并在少量机器人轨迹后训练 action-conditioned world model，用于未见环境中的物理规划。它的意义不是证明 latent world model 已解决通用因果推理，而是说明高维感知、状态预测和动作规划不必全部先压成离散 SCM 变量。

反过来，潜在世界模型也不能替代显式因果语义：潜在状态可预测并不意味着因果变量可识别；潜在空间的干预方向可能不唯一；高预测准确率也不保证反事实个体一致性或因果解释正确。

**架构决策：** Zhouyi-AI 不应把“所有知识都必须先转成符号因果图”设为硬约束，也不应把 latent prediction 等同于因果理解。需要双层世界表示：
- Latent dynamics：处理高维、连续、感知驱动的状态和动作后果预测；
- Typed causal model：处理可命名变量、机制假设、干预语义、识别状态和可验证反事实；
- Alignment/grounding：把 latent state 的可观测证据映射到带来源的结构变量；映射不确定时保留多个绑定；
- Cross-check：用可执行机制约束潜在模型预测，用新观测和预测误差反过来修订机制候选。

### O2. 自我反驳：单一 recurrent state 不能代表全部记忆

Titans（NeurIPS 2025）把 attention 视为短期精确依赖建模，把可学习神经记忆作为长期记忆，并将任务相关的 persistent memory 参数单独区分。其结果支持研究“测试时学习如何记忆”，但并不意味着一个神经记忆模块可以无损保存所有类型的信息。

**架构决策：** Zhouyi-AI 的记忆至少分为：
1. Working context：当前任务的精确、短期上下文；
2. Episodic memory：事件、行动、结果、时间和来源；
3. Semantic memory：可迁移概念、关系和知识；
4. Causal/mechanism memory：版本化 SCM、适用域、识别假设和反例；
5. Procedural memory：技能、程序、工具调用和经验证的策略；
6. Persistent task memory：跨会话稳定的目标、约束和系统级知识。

各类记忆可共享索引、压缩和检索基础设施，但必须有不同的写入门槛、遗忘策略、冲突解决和验证规则。对因果机制记忆，不能仅因高频共现就写入长期知识；对情景记忆，必须保留“谁在什么环境下观察/执行了什么”的 provenance。

### O3. 自我反驳：SSM 与 Transformer 不是完全独立的理论阵营

Dao & Gu 的 State Space Duality（ICML 2024）建立了 SSM 与 attention 变体之间的结构联系，并提出 Mamba-2 的硬件友好计算形式。由此可见，单纯把 GRU、SSM、attention 当作互斥世界观，会错过它们在矩阵分解、状态更新和硬件映射上的统一视角。

**架构决策：** 架构比较必须拆成三个层面：
- 表示假设：显式状态、内容寻址、动态选择、局部/全局依赖；
- 计算算法：递归、卷积、scan、块矩阵、attention；
- 硬件实现：融合内核、内存访问、并行度、缓存和批处理。

#736 的 associative scan 只覆盖其中一类仿射递推。后续应把数学上可并行的形式和真实设备上的有效吞吐分开报告；不能用 O(log T) scan depth 代替实测 token/s。

### O4. 当前更合理的系统假设：多表征、共享契约、可替换计算核心

研究一个可替换的认知运行时，而不是预设单体 backbone：

```text
Perception / Language Inputs
          |
   Grounded Shared State
          |
   +------+-----------------------+
   |                              |
Latent World Model          Typed Knowledge State
   |                              |
Action-conditioned          Analogy / Composition
Prediction                  / Logic / Causal SCM
   |                              |
   +---------- Cross-check -------+
                  |
       Active Experiment / Planner
                  |
          Environment / Tools
                  |
       Observation + Evidence
                  |
       Memory / Belief Revision
                  |
       Language / Action Output
```

共享契约必须规定变量、事件、时间、来源、动作、状态转移、机制假设、不确定性和资源预算；具体表示可包含连续 latent、稀疏图/超图、可执行程序和自然语言。系统应允许一个任务同时使用多种表示，而不是强迫所有任务通过单一符号化瓶颈。

### O5. 可证伪架构实验

新增以下实验，不因新论文结果直接替换现有主干：

- W1 Latent-only vs explicit-SCM vs hybrid：比较观察预测、干预预测、反事实一致性和 OOD 机制迁移；
- W2 Action-free pretraining vs action-conditioned post-training：测量动作后果预测是否真正改善，控制交互数据量；
- W3 Single-state vs hierarchical memory：测量精确召回、跨会话目标保持、机制更新和旧知识遗忘；
- W4 GRU vs scan vs selective SSM vs attention/SSM hybrid：同时匹配参数、训练 FLOPs 和推理 FLOPs，测量真实设备延迟与吞吐；
- W5 Shared state contract ablation：移除 provenance、typed relations、uncertainty 或 mechanism versioning，检查错误传播；
- W6 Cross-representation consistency：同一任务分别以文本、结构图、latent observation 和动作轨迹输入，检查预测与机制结论是否一致。

每项实验必须报告模型参数、训练样本曝光、训练/推理 FLOPs、数据来源、设备、延迟、内存、准确率、校准、失败案例和多随机种子区间。

### O6. 参考来源

- Assran et al. (2025), *V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning*. https://arxiv.org/abs/2506.09985
- Behrouz et al. (NeurIPS 2025), *Titans: Learning to Memorize at Test Time*. https://proceedings.neurips.cc/paper_files/paper/2025/hash/a4ca07aa108036f80cbb5b82285fd4b1-Abstract-Conference.html
- Dao & Gu (ICML 2024), *Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality*. https://proceedings.mlr.press/v235/dao24a.html

这些研究分别提供世界模型、测试时记忆和状态空间计算的候选机制；都不能单独证明 Zhouyi-AI 的整体架构正确。


### O7. 本地部署约束必须成为架构实验的一等指标

Zhouyi-AI 的目标环境包含个人设备完全本地运行，因此模型能力实验和部署性能实验必须分开，但最终必须同时过门槛。部署报告至少记录：
- 目标硬件、可用内存/显存、功耗和运行时版本；
- 模型参数、量化精度、KV/cache/状态记忆占用；
- batch=1 的首 token 延迟、持续单请求 tokens/s、长上下文衰减；
- 冷启动与热启动、prefill 与 decode、峰值内存和稳定运行时间；
- 同等硬件、同等量化、同等上下文和同等质量门槛下的对照。

当前项目提出的部署目标为首 token 延迟不超过 2 秒、持续单请求生成速度不低于 200 tokens/s，并以 DeepSeek V4 作为能力参照。这些是目标门槛，不是当前已实现性能。不得用多请求吞吐、短时峰值或低质量退化换取表面速度。若某架构在服务器上更快、在本地设备上更慢，必须如实保留两套结论。


## 25. 轮次 P：自主进化从“自改代码”转向“发现学习规则”

### P1. 新证据：可学习的更新规则可以从多智能体经验中发现

Oh et al., *Discovering state-of-the-art reinforcement learning algorithms*（Nature, 2025-10-22）提出 DiscoRL：多个 agent 在多种复杂环境中并行交互，meta-network 读取 agent 的预测、策略、奖励和终止信息，生成 agent 更新目标；外层通过 meta-gradient 优化该更新规则。论文报告，发现的规则在 Atari 上超过所比较的手工 RL 规则，并在未参与发现的 ProcGen 等环境上取得较强迁移。论文还报告，环境复杂度与多样性对发现规则的泛化很重要。

这项研究不证明模型能自主发明通用智能，也不证明发现的 RL 更新规则可以直接迁移到语言模型。但它给 Zhouyi-AI 一个比“让模型自己修改 Python 代码”更严谨的研究方向：**在多个 agent、多个环境和独立评估器之间，学习更好的学习规则、记忆更新规则、实验策略和规划策略。**

### P2. 进化对象需要分层

将可被研究和优化的对象拆为：
- Parameter adaptation：参数更新、优化器与学习率调度；
- Representation learning：状态、关系、类象和机制表征的更新；
- Memory policy：写入、检索、压缩、遗忘和冲突处理规则；
- Belief revision：新证据到来时更新因果候选和不确定性的规则；
- Experiment policy：选择观测、干预、样本量和停止条件的策略；
- Planning policy：目标分解、动作选择、风险和资源分配；
- Architecture policy：在受限候选空间内提出模块组合或替换。

不同层级的晋级门槛不同。低层参数更新不能绕过高层结构验证；架构搜索也不能直接修改锁定测试或唯一稳定模型。

### P3. 建议的多层自主进化实验

1. 建立一组结构不同、能力互补的 agent，而不是只复制同一个模型的随机种子。
2. 在多个训练环境中收集交互轨迹、预测误差、动作回执、记忆变化和学习曲线。
3. 由 meta-controller 提出候选更新目标/策略，不让被优化 agent 自己生成唯一奖励。
4. 使用外层元优化或进化搜索优化 agent 的学习速度、跨环境迁移、旧任务保持和资源效率。
5. 将环境按机制族和任务家族隔离；训练环境用于发现，独立环境用于验证，锁定环境用于最终晋级。
6. 报告多种子 IQM/置信区间、学习曲线面积、样本效率、遗忘率、跨域迁移、计算成本和失败率。
7. 只有在独立评估中稳定优于手工规则、随机搜索和简单元学习基线，才允许晋级；失败候选和负面结果必须保留。

### P4. 对 Zhouyi-AI 的边界约束

- DiscoRL 的成功发生在特定 RL 任务和大规模环境交互中，不能外推为通用 AGI 自我进化。
- 训练环境越多不一定越好；必须检测环境泄漏、任务分布偏置和 reward hacking。
- meta-controller 也可能过拟合训练环境或利用 evaluator 漏洞；评估器应独立、锁定，并加入对抗性环境。
- 自生成轨迹不能自动成为真实知识；每条记忆必须保留环境、动作、结果和来源。
- 自动发现的更新规则要通过可解释的行为诊断和反事实测试，不能只按回报分数晋级。

### P5. 可证伪实验

- Evolve-1：手工规则、随机规则、元学习规则在同等环境交互预算下的比较；
- Evolve-2：训练环境数量/多样性与未见机制族泛化之间的关系；
- Evolve-3：只优化策略更新 vs 同时优化预测表征/记忆更新；
- Evolve-4：有无独立 evaluator、锁定 holdout 和对抗环境的消融；
- Evolve-5：学习速度提升是否以长期遗忘、校准退化或资源成本增加为代价；
- Evolve-6：将学习规则迁移到因果 belief update、主动实验和工具规划时是否仍然有效。

### P6. 参考来源

Oh et al. (2025), *Discovering state-of-the-art reinforcement learning algorithms*, Nature 648, 312–319. https://www.nature.com/articles/s41586-025-09761-x

该结果支持研究群体经验驱动的学习规则发现，不代表 Zhouyi-AI 已实现自主进化。


## 26. 轮次 Q：参数匹配 GRU 实验完成后，修正语言主干诊断（2026-12-08）

本轮读取了 #750 与 #751 的实际 GitHub Actions artifact，而非只根据 PR 说明推断。

### Q1. 曝光预算审计：Bigram 的优势仍然存在

#750 的精确审计确认：
- 训练样本每轮 8,062 个，10 轮总曝光 80,620；
- 去重后的 prefix-target 示例为 67,973；
- 全部可用训练目标位置为 233,405，是总训练曝光的约 2.90 倍；
- 曝光匹配 Bigram 在 4,096 个开发样本上达到 7.60833 bits/codepoint、18.6768% Top-1；
- 全语料 Bigram 为 7.24742 bits/codepoint、19.0674% Top-1。

因此，必须区分 full-corpus baseline 与 exposure-matched baseline；但即使采用更严格的曝光匹配，Bigram 仍明显强于本轮神经模型。

### Q2. 参数匹配 GRU：改善 Classiang，但未超过简单基线

#751 的 exact-head Actions run 通过，artifact 为 `parameter-matched-gru-prefix-seed17-v1`。报告绑定 checkpoint SHA-256，并声明未打开 locked test。

| 模型/基线 | 参数量 | 训练目标曝光 | Depth-3 NLL（noise=1.0） | Top-1 |
|---|---:|---:|---:|---:|
| Classiang（#750 checkpoint） | 62,692 | 80,620 | 8.29240 | 8.47% |
| GRU（#751） | 63,028 | 80,620 | 7.84581 | 11.89% |
| Exposure-matched Bigram | 非神经计数基线 | 80,620 次曝光计数 | 7.60833 | 18.68% |

GRU 参数比 Classiang 多 336 个（约 0.54%），但其 NLL 改善约 0.4466 bits/codepoint、Top-1 提升约 3.42 个百分点。说明在当前实验条件下，Classiang 深层预测头并非最佳时间序列计算器。

然而 GRU 仍比曝光匹配 Bigram 高 0.2375 bits/codepoint，Top-1 低约 6.79 个百分点。故不能据此晋级 GRU，也不能宣称原生语言能力已经成立。

### Q3. 同一 24 个纯词表内提示：GRU 有改善，但生成仍然塌缩

两份报告使用完全相同的 24 个 known-only prompts：
- Classiang 的平均 pairwise next-token JSD 为 0.000558 nats；
- GRU 为 0.02325 nats，约为前者的 41.7 倍；
- 两者跨提示的 Top-1 类别数均为 1；
- Classiang 的 UNK-suppressed 后缀只有 1 种；
- GRU 后缀有 5 种，但五种输出均只由标点与空白字符构成，没有形成有效文本续写。

因此，GRU 对提示的分布敏感性有实质改善，但这不等于语义条件化生成。Top-1 不变、JSD 增加、输出多样性增加和语言质量是不同指标，不能混用。

### Q4. 根因判断再次修正

当前证据支持：
1. UNK 类别塌缩是 Classiang 深层预测头的具体故障，但不是整个项目语言失败的唯一根因。
2. 在参数量与样本曝光匹配条件下，标准 GRU 优于当前 Classiang checkpoint，说明现有 Classiang slot/depth 组合存在可修复的优化或表示问题。
3. GRU 仍落后于曝光匹配 Bigram，说明问题还涉及训练目标、语料规模/覆盖、上下文有效利用和输出分布，而不是仅替换 backbone。
4. 目前单种子 GRU 实验只能作为第一轮诊断；必须进行多种子和训练预算扩展，不能据此做架构最终决策。

### Q5. 下一轮最小判别实验

- L1：在相同曝光预算下比较 2/3/4/5-gram、带平滑 n-gram、GRU、Classiang、轻量 attention/Transformer。
- L2：固定架构，分别增加训练曝光、训练语料多样性、上下文长度，定位数据与上下文瓶颈。
- L3：对相同模型做 prefix length 分桶、字符频率分桶、记录来源分桶，检查模型究竟使用了哪些上下文信息。
- L4：比较 next-token NLL、Top-1、prompt JSD、top-k 覆盖、后缀多样性、字符/词法合法性和人工盲评；不以单一生成多样性替代语言质量。
- L5：至少 5 个随机种子，报告均值、标准差/置信区间；开发集选择与锁定测试必须分离。
- L6：在达到 Bigram 以上的稳健语言建模门槛前，不把因果、类象或超图模块的集成作为语言塌缩修复方案。

### Q6. 证据来源

- #750 baseline fairness audit: https://github.com/qingjian0/zhouyi-ai/actions/runs/47906058098
- #751 parameter-matched GRU baseline: https://github.com/qingjian0/zhouyi-ai/actions/runs/47963408828
- #744 prefix objective and UNK diagnostic: https://github.com/qingjian0/zhouyi-ai/pull/744

以上结果均为开发集研究结果，不是 locked-test 结果，也不构成语义语言能力证明。


## 27. 轮次 R：并行 Scan 的实际微基准结果与硬件边界

检查了 #736 的精确 Actions artifact（CPU、PyTorch 2.15.0、单线程、d_model=64、每组 10 次试验）。该结果只覆盖 affine recurrence/scan mixer，不包含完整 Classiang 投影、workspace、语言头和数据加载。

| Batch | Sequence | Prefix scan / sequential recurrence | Scan mixer / GRU |
|---:|---:|---:|---:|
| 1 | 32 | 1.25× | 1.57× |
| 1 | 128 | 2.46× | 3.50× |
| 1 | 512 | 2.41× | 3.30× |
| 4 | 32 | 0.84× | 1.36× |
| 4 | 128 | 0.99× | 1.93× |
| 4 | 512 | 0.46× | 1.06× |

最大绝对输出误差约 (9.54\times10^{-7})，支持该微基准中 scan 与顺序参考的数值一致性。

### R1. 解释与反证

- Batch=1 且序列较长时，prefix scan 有明显优势；
- Batch=4、序列长度 512 时，prefix scan 本身约慢 2.17 倍；
- 完整 scan mixer 相对 GRU 的优势随 batch/sequence 变化，不能由一个平均倍数代表；
- 数值一致性只证明该仿射递推实现正确，不证明模型表达能力、语言质量或端到端吞吐。

### R2. 架构决策

保留 associative scan 作为可替换的计算内核候选，不把它等同于 Classiang 的最终主干。后续必须在相同完整模型、相同参数、相同数据、相同 batch、相同设备上比较端到端训练和推理，并分别测量：
- prefill 与 autoregressive decode；
- batch=1 与并发 batch；
- 短/中/长上下文；
- CPU 与目标 GPU/NPU；
- 峰值内存、首 token 延迟和持续生成速度。

来源：#736 exact-head run https://github.com/qingjian0/zhouyi-ai/actions/runs/47724067922 ，artifact `native-classiang-parallel-scan-benchmark`。


## 28. 轮次 S：记忆架构的真实压力结果与晋级边界

检查了 #748 精确代码头 `56c4746f116133c6cde8bf9a83076cb811d8606c` 的完整 CI：
- Focused memory workflow #62：成功，17 步全部通过，包含 50 个单元测试、编译、九模型 recall、五种子 optimizer sweep、paired FLA decay、collision/gate stress 与 artifact 上传。
- Full research validation #892：成功，E01/E02 全部通过。
- 结果均来自 16 个 one-hot key、8 个 one-hot value 的合成 associative recall，不是自然语言记忆能力。

### S1. 当前小型合成任务上的候选排序

九模型、五随机种子报告中，GDN-2 与 Integral-GDN2 的均值高于此前 dual-timescale；但方差很大：

| 模型 | Unique all / long | Repeated all / long | 参数量 | 状态标量 |
|---|---:|---:|---:|---:|
| Dual-timescale | 77.31% / 65.09% | 76.90% / 66.30% | 2,383 | 272 |
| GDN-2 | 80.10% / 76.67% | 83.95% / 81.69% | 3,328 | 128 |
| Integral-GDN2 | 86.08% / 83.03% | 85.10% / 83.13% | 4,192 | 256 |

GDN-2 五种子标准差：unique all 27.25 个百分点、unique long 31.99；Integral-GDN2：17.25 和 20.92。高均值不能掩盖明显的 seed bimodality。模型间参数、状态大小也不匹配，训练 steps/examples 匹配不等于 FLOPs、带宽或 wall-clock 匹配。

### S2. 机制压力测试揭示的是 trade-off，不是全面胜出

mean-matched collision 测试固定平均 erase/write gate 为 beta=0.75，只改变通道分配。结果显示，在高相似键下，通道异质性可以略微减少部分 collateral drift，但会提高目标覆盖误差；在更高键数和相似度条件下，这种 collateral 优势还会消失或反转。

因此，GDN-2 的 channel-wise erase/write 不能被简单解释为“更少干扰”。它在保留非目标记忆与精确覆盖目标记忆之间形成可调 trade-off。必须同时评估：
- pre-overwrite retrieval error；
- post-overwrite target error；
- collateral drift on untouched keys；
- 旧事实失效/撤销后的残留；
- 无答案和近似键误检。

### S3. 学习率与门控初始化敏感

五种子 AdamW 学习率扫描显示，在 300 steps 的受限训练预算内：
- LR=0.003 是当前扫描中相对较好的点，但 seed 方差仍高；
- 降到 0.0015 后 GDN-2 / Integral-GDN2 的 recall 和最后 40 步 loss 均恶化；
- 降到 0.00075 后进一步接近未学会的状态。

这不是“学习率越小越稳定”的简单情形。FLA-inspired low-rank decay 在 paired initialization 下减少 95 个参数，但没有带来稳定 recall 提升；对 Integral-GDN2 的 unique-key 结果有明显退化。故 uniform decay 保留为当前默认研究对照，low-rank 仅保留可选消融。

### S4. 研发决策

1. 不把 #748 的 dual-timescale、GDN-2 或 Integral-GDN2 直接升为默认语言主干。
2. 将记忆系统拆成工作态/神经快速态/事件记忆/持久证据/结构知识/程序记忆；快速神经状态不能作为唯一权威事实来源。
3. 对神经记忆优先扩展连续键碰撞、长写入、删除/撤销、时间冲突、no-answer、语义别名和多跳证据，而不是继续只增加 one-hot key 数量。
4. 与 ZPCM/M2 的证据持久化、SymbolGraph 的结构关系和 CPG-EI 的组合推理建立清晰接口，避免重复造持久事实库。
5. 对所有候选分别匹配参数、状态字节、FLOPs 和 wall time；并用多种子区间与 seed-level failure rate 作为晋级条件。

### S5. 证据来源

- #748 focused exact-head CI #62: https://github.com/qingjian0/zhouyi-ai/actions/runs/47795379628
- #748 full research validation #892: https://github.com/qingjian0/zhouyi-ai/actions/runs/47795379668
- #748 memory research program: https://github.com/qingjian0/zhouyi-ai/blob/research/classiang-content-addressable-memory-20261207/docs/CLASSIANG_MEMORY_RESEARCH_PROGRAM_V2.md

该结果证明的是一个小型合成记忆任务上若干机制候选的可运行性与相对表现，不证明语义记忆、自然语言理解、因果推理或长期自主学习能力。


## 29. 轮次 T：同一机制的 YES / NO / UNKNOWN 证据敏感性三元组

### T1. 研究缺口

此前的 `narrative_dataset.py` 每次只生成一个规则/叙事任务。即使标签由 SCM oracle 计算，也无法系统检验同一机制在证据改变时是否正确地从确定答案退化为 UNKNOWN。

### T2. 已实现的最小诊断三元组

新增 `generate_diagnostic_triad(seed, case_index)`：
- 同一个 SCM、同一个事实世界、同一个目标变量；
- YES 与 NO 使用完全相同的事实观测，但对首个内生变量施加相反干预；
- UNKNOWN 使用 YES 的相同干预，但移除目标变量的关键事实观测；
- 每个内生变量具有独立外生噪声输入，使移除目标事实后目标噪声保持未识别；
- 三个标签均由精确 SCM 反事实 oracle 计算，不由语言模型投票；
- 保留 source case ID、机制、事实证据、干预、兼容世界数和 synthetic provenance。

该设计使同一机制上的 YES/NO 差异来自干预，而 YES→UNKNOWN 差异来自必要证据删除。测试还从序列化机制独立重建 SCM，复算三种标签和兼容世界数。

### T3. 重要边界

这仍是受控布尔机制和窄模板语言，不是自由自然语言因果理解。它只覆盖一个被精确构造的必要证据删除场景，不等于完整的 critical/redundant/source/conflict 证据基准。后续应增加：
- 冗余证据加入后标签保持；
- 非关键证据删除后标签保持；
- 多来源冲突与来源可信度；
- 长叙事、共指、否定、例外、时态与多行动者；
- 同机制跨不同表述模板的 train/dev/test 家族隔离。

### T4. 验收

新增 `test_diagnostic_triad.py`，覆盖 100 个 triad 的 YES/NO/UNKNOWN 标签、事实一致性、干预对照、关键证据移除、确定性生成和 40 个机制的 oracle 重建。此代码在当前文档更新时已推送，但尚未获得 exact-head CI 结果；不得报告测试通过。


## 30. 轮次 U：跨时间、跨对象的纵向证据一致性原型

### U1. 为什么单次 SCM / ModelBelief 不够

单次 SCM Oracle 只对一个给定模型、一个事实观测集合和一个干预查询做精确枚举。普通 `ModelBelief` 只根据当前单次观测淘汰不兼容模型。它们都不能表达“同一个对象跨时间保持稳定因素、同时受到不同时间扰动、且测量过程可能出错”的联合约束。

新增 `longitudinal_belief.py`，把小型有限世界模型拆成三类外生因素：
- Stable variables：同一个 unit 的跨时间稳定因素；不同 unit 独立抽取；
- Process variables：同一个 unit 与 process_context 共享的过程扰动；不同 context 可独立变化；
- Measurement variables：每条证据记录独立枚举的测量噪声。

`EvidenceRecord` 显式保留 record_id、unit_id、time、variable、outcome、kind、intervention、process_context 和 reference_ids。候选机制通过 latent transition 与 measurement functions，对一个 unit 的完整历史做联合可满足性检查；latent transition 可读取更早 record_id 的潜在状态，从而表达滞后依赖。

### U2. 已实现的语义检查

当前测试覆盖：
- 同一 unit 的 stable latent 必须跨时间保持一致；
- 不同 unit 的 stable latent 不得被错误绑定；
- process noise 可以随时间/context 改变，也会在同一 context 内共享；
- measurement noise 在记录之间独立；
- intervention 与 counterfactual 是显式记录类型；
- counterfactual 需要同一 unit 的已知 factual observation 作为依据；
- counterfactual 不得引用 intervention 结果或未来 observation；
- 记录 ID 重复拒绝；
- lagged state 可以读取先前时刻的 latent；
- 不把兼容 assignment 数量解释成 posterior probability。

### U3. 自我反驳与边界

这是一个有限布尔、存在性兼容性 oracle，不是动态贝叶斯网络或真实纵向统计估计器：
- 不估计 stable/process/measurement 因素的概率分布；
- 不估计平均处理效应、异质处理效应或置信区间；
- 不自动发现 latent transition 或 measurement function；
- 组合噪声状态数指数增长，只适合小型可审计用例；
- 当前候选函数必须自行正确实现 intervention semantics；
- `counterfactual` 记录仅允许作为 simulator/environment 独立给出的 oracle-labelled hypothetical constraint。模型自己生成的反事实预测不能回灌为真实证据，否则会产生自证循环。

### U4. 下一步研究

1. 将 stable identity、time-varying process、measurement model 与 SCM 的外生状态接口统一，避免两套重复的因果语义。
2. 增加部分观测、多变量观测、时间区间、缺失非随机和测量偏差。
3. 增加跨对象层级（个体/群体/环境）与共享环境冲击，区分 unit-specific stable factors 和 group-level confounding。
4. 引入可识别性与部分识别结果，而不是只返回候选是否存在。
5. 用仿真环境生成观测/干预/反事实标签，严格隔离真实观测和 oracle-only counterfactual constraints。
6. 后续再扩展概率模型、粒子/变分推断和连续状态；先保留当前有限 oracle 作为语义基准。

该原型证明的是小型纵向证据约束可以被显式表示和测试，不证明系统已经具备持续世界建模或跨时间因果识别能力。


## 31. 轮次 V：模板叙事解析器最小闭环

### V1. 已实现

新增 `controlled_narrative_parser.py`，只接受 `narrative_dataset.py` 生成的严格受控语法：
- 解析一输入根变量和“一个内生父变量 + 一个外生噪声”的机制句；
- 解析显式事实观测；
- 解析明确的 `do(X=x)` 干预句；
- 解析目标变量反事实问题；
- 重建有限布尔 SCM，枚举兼容外生状态并执行反事实 oracle。

不支持的句式直接返回 `NarrativeParseError`，不尝试猜测或静默补全。新增测试将解析器输出与源 SCM oracle 的标签、正/负兼容世界数逐项比较，并覆盖 YES/NO/UNKNOWN 三元组。

### V2. 该闭环能证明什么

它证明数据生成器、窄模板语言、结构方程重建和 SCM 执行器之间可以建立可复算的语义闭环。它可作为未来神经解析器的 exact-template control / upper-bound baseline。

### V3. 它不能证明什么

该解析器是正则表达式与确定性语法规则，不是神经语言理解系统。它不处理自由叙事、代词共指、隐含机制、因果暗示、否定作用域、例外、跨句条件、主体切换、时间表达或来源冲突。不能把模板解析准确率报告为自然语言因果理解准确率。

### V4. 下一阶段真正的 NLP 任务

1. 保持同一 SCM source ID，人工编写多种不同叙事版本，按机制族隔离训练/验证/测试。
2. 神经解析器输出带证据 span 的 typed event/variable/agent/time/observation/intervention/mechanism candidates，而不是直接输出答案。
3. 对每个候选机制保留多种解释，并通过可执行 SCM 检查其与事实和叙事约束是否一致。
4. 单独评估事件抽取、因果关系抽取、机制恢复、干预识别、反事实预测和最终标签。
5. 用人工审核样本估计自动标注器误差；解析器自身的不确定性必须进入下游候选集合，不能伪装成事实。

当前新增的模板解析器测试仍需 exact-head CI；在 CI 完成前不报告测试通过。


### U5. 反事实标签不能伪装成后续真实事件

代码审查发现：若将 oracle-labelled counterfactual record 放入纵向历史，并把它作为后续 latent transition 的 prior state，就会把“假设世界的结果”错误写进“实际时间线”。现已修正：counterfactual 约束仍可用于候选机制的合成一致性检查，但不会进入传给未来时间点的 `prior_latents`。新增回归测试验证该隔离。

这仍要求调用者明确区分真实观测、真实干预结果和模拟器给出的反事实标签；不能把后者作为现实世界的新观测写入持久记忆。
