# 原生类象基础模型 E 阶段架构契约 v1

状态：E 阶段实施契约；不是训练完成或能力验收报告。  
目标：在 A–D 的证据、数据、组合学习与动态修正基础上，形成 Zhouyi-AI 从随机初始化训练、拥有独立参数/权重/训练/推理/更新机制的 CPG-EI 原生基础模型；原生结构认知与自然语言建模必须共同发展，外部预训练模型不得充当本体。

## 1. 交付定义

E 阶段交付的是一个可训练、可推理、可持续更新的原生结构认知模型，而不是把现有三分类器改名为 Foundation Model，也不是把外部语言模型包装成项目模型。

结构认知核心的计算对象是带来源和上下文的象元、角色、关系、过程与稀疏超边。模型还必须拥有从随机初始化训练的原生自然语言分支及其独立权重；Tokenizer 可以是可替换的输入适配器，但外部语言模型不能替代原生语言建模或结构推理。

E 的代码交付与模型能力验收分开：
- 工程交付：架构、参数、训练入口、checkpoint、推理 API、增量更新 API、测试和可复现实验。
- 能力交付：必须使用通过 M19/M1/M2 准入的真实 Gold，并通过来源族隔离、组合 OOD、跨域迁移、反例修正和强基线对照。
- 没有合格真实 Gold 时，可以完成工程实现和合成结构 smoke，但不得声称模型已经学会古籍语义或具备通用类象能力。

## 2. 架构边界

### 2.1 原生输入表示
复用现有 SymbolGraph、Symbol、Relation、EvidenceRef、M19/M1/M2 receipts、YiXiang state/context DTO。不得另建第二套证据账本、符号图或候选注册表。

每个训练样本保留：
- source lineage / source family / group identity；
- 观察与象元的类型、属性、角色绑定；
- 有序关系、条件、上下文及关系证据；
- 人工审核、仲裁、许可和训练用途状态；
- 明确 positive / negative / unknown，不把 unknown 当 negative。

### 2.2 原生编码器
采用独立槽位编码 + 角色感知聚合 + 稀疏关系交互：
1. 每个象元/关系槽独立编码，不使用 token 自回归状态，也不使用 Transformer self-attention。
2. 通过共享参数的类型/角色/属性投影获得结构向量。
3. 通过稀疏二元交互、任意槽位两两交互和因子化高阶超边交互表达组合。
4. 显式注入任务条件、动态状态与上下文差分。
5. 输出保留槽位、角色、证据和交互 trace；预算耗尽必须显式报告截断。

### 2.3 多任务学习头
共享原生结构表征，但任务头独立、损失可审计：
- 取象/属性候选：多标签属性评分与拒绝；
- 立类/辨类：正例、明确负例、未知例的边界评分；
- 比类/映射：角色对应与关系保持评分；
- 推类/组合：稀疏有序组合与高阶结构兼容评分；
- 验类/反例：反例冲突评分与局部责任槽定位；
- 拒绝/校准：词表覆盖、证据准入、预测置信分别门控。

不能从现有单一三分类标签虚构其他任务监督。首版 `ReviewedTaskAnnotation` 要求每条任务标签独立携带 example_id、task、label、source_family、group_id、evidence_ids、reviewer_id、adjudication_id、scope、reviewed 与固定的 `human_reviewed_task` label_basis；标签证据必须是对应已准入样本证据的非空子集。训练与校准均拒绝缺少独立审阅/仲裁、跨来源族/组、证据不匹配或 split 不匹配的标签。各任务缺少独立标注时，只能使用明确定义的结构自监督目标，并在报告中区分监督来源。

### 2.4 原生自然语言建模分支（E 必需，当前未完成）

- 自有词元/字节表示、编码/解码参数与训练入口；权重从随机初始化训练，不加载 Qwen/SmolLM 或其他预训练底座。
- 自然语言目标与结构目标共同进入训练体系：至少覆盖文本去噪/片段重建、序列一致性、文本到结构 grounding、结构到语言表达及证据跨度保持。
- 语言分支与结构分支通过可审计的共享潜在表示/对齐目标协同；不得仅把外部模型当作可插拔输入输出层后宣称项目拥有基础模型。
- #618 的 Transformer/GRU 语言模型只能作为独立消融/对照，不作为原生模型权重或能力来源。具体序列算子应以匹配数据与计算预算的实验选择，不能凭架构名称宣称优势。
- 当前 PR 已实现独立结构编码器与联合结构多任务优化，但尚未实现原生自然语言分支、文本训练数据准入及跨模态联合对齐；因此当前仍是 E 阶段结构核心原型，不是完整原生基础模型。

## 3. 训练与更新

- 训练进程只读取 train；validation 只用于超参数/置信校准；locked-test 由独立进程在 checkpoint 封存后读取。
- 结构与语言目标在有授权配对数据时进行联合优化；无配对标注时分别训练并明确报告，不能伪造跨模态监督。
- 所有参数更新必须可复现：seed、优化器、学习率、训练步数、样本顺序、数据和 checkpoint digest 均进入报告。
- 首版提供确定性 mini-batch/流式训练接口，避免把全量语料复制进内存。
- 增量知识更新必须是 evidence-bound、版本化、可撤销的更新；未经审核的建议只进入候选队列，不直接改变 Gold 或正式模型知识。
- 更新前后报告旧域保持、目标域增益、遗忘量和校准漂移；未通过回归门禁的更新不得发布。

## 4. 推理契约

推理输入为 SymbolGraph + 明确任务 + 候选/观察 + 上下文 + 预算。输出必须包含：
- 结构化预测和备选候选；
- 角色映射、关系顺序与超边交互依据；
- evidence IDs、source lineage、review status；
- confidence、coverage、abstention reason；
- 适用条件、未知项、冲突和搜索截断状态；
- 模型版本、checkpoint digest、输入 digest。

模型不能把候选生成、结构兼容或相关性提升为因果结论；不能把模型建议自动写回 Gold。

## 5. 复用与对照

- #620–#622 的原生 SymbolGraph、CPG-EI 互操作和 M58 非路径映射是结构输入/搜索基础。
- #624 的 ParallelSparseHyperedgeModel 是非自回归高阶组合候选组件/对照，不单独等同于基础模型。
- NativeRelationalCompositionModel 保留为递归基线。
- Omega Transformer/GRU 仅保留为外部架构消融对照，不进入原生主干。
- 复用 M19/M1/M2 准入、locked-test 隔离、证据校验和现有 YiXiang adapter。

## 6. E 阶段验收门槛

### 工程门槛
1. 独立原生模型类、参数 schema 和版本化 checkpoint。
2. 结构编码器与多任务 head 的前向、梯度和有限值检查。
3. train-only 训练、validation-only 校准、独立 locked-test evaluator。
4. clean-checkout 训练与推理 CLI/API。
5. 增量更新、撤销/回滚、模型版本与证据谱系。
6. 确定性单测、端到端测试、流式/RSS 基准、checkpoint 损坏与恢复测试。
7. 原生自然语言分支必须有独立参数、从零训练、文本推理/生成入口及可复现语言建模指标。
8. 结构—语言共享表示与双向 grounding 必须通过配对数据消融验证。

### 科学门槛
1. 真实、许可核验、独立审阅的 Gold 数据；
2. 来源族/对象族/关系模板族隔离；
3. 组合 OOD、非相邻组合、顺序反转、角色置换；
4. 跨领域关系保持迁移；
5. 表面相似但结构错误、表面差异但结构保持；
6. 反例局部修订与旧知识保持；
7. 与递归基线、符号基线及预算匹配强基线对照；
8. 多随机种子、置信区间、校准与拒绝质量。

## 7. 当前已知阻塞

截至 2026-11-29，仓库记录的历史 Gold 仍未通过准入：来源目录 148 项未导入；43 条语料记录及 52 条 claims 未完成审核；许可/训练权利和逐页 witness locator 仍有缺口。另，原生自然语言分支与跨模态联合训练尚未实现，任务标注独立 M2/M19 准入回执也未完成。故 E 的工程实现可以继续，但完整模型训练和 F 阶段科学能力验收仍被数据与模型缺口阻塞。

## 8. 明确禁止的完成声明

以下均不算 E 完成：
- 把现有三分类关系组合器改名为基础模型；
- 只有随机初始化参数、架构文档或 API 空壳；
- 只有合成模板 smoke 分数；
- 只通过 CI 而没有能力评测；
- 用外部 Transformer/LLM 的输出冒充原生模型能力；
- 把候选预测、上下文敏感性或类比结果宣称为因果发现。


## E implementation follow-up

- The first implementation now owns an independent role-bound slot encoder, token/relation/role embeddings, position parameters, all-pairs and n-way interactions, and a native composition head. It no longer inherits from or loads the C-stage `ParallelSparseHyperedgeModel`.
- Composition and auxiliary task losses now jointly update the shared structural encoder in each training step; a regression test verifies that changing task targets changes shared encoder parameters.
- The implementation requires typed `ReviewedTaskAnnotation` records for every auxiliary task target. Each annotation is bound to the exact admitted example, source family, group, and a non-empty subset of that example's admitted evidence IDs, with explicit independent reviewer, adjudicator, and scope.
- Training and validation calibration reject plain string labels and reject annotation/evidence identity mismatches. Calibration writes are applied only after all requested task heads have passed validation.
- Training and incremental-update reports preserve per-annotation review and evidence provenance.
- This is an engineering schema and enforcement boundary; it does not create real reviewed annotations or satisfy the missing Gold data prerequisite.


## Verified Gold trainer and locked task evaluation integration

The E backend is now selectable through `train_verified_native_model(..., model_backend="foundation")` and the native operator CLI. This mode requires explicit task label spaces plus separate train, validation, and locked-test task-annotation JSONL files.

- Train and validation task annotations are loaded only by the training process; each typed record must bind to the exact admitted composition example, source family, group, and a non-empty subset of its admitted evidence IDs.
- The locked-test task-annotation file is hashed in the isolated preflight process. The training process does not parse it. Its digest is passed to the separate post-checkpoint evaluator, which rechecks the digest before and after evaluation.
- The locked evaluator dispatches the foundation checkpoint, verifies the task-head set against the separately reviewed locked-test annotation set, and reports per-task accuracy, decision coverage, selective accuracy, and confusion matrices.
- Training and validation task-annotation file digests and annotation provenance are retained in the training report; locked-test task metrics and the locked annotation digest are copied into the final report.

This closes the engineering route from admitted train/validation examples through joint structural multi-task training and calibration to a separate task-aware locked-test evaluator. It does **not** yet provide a separate M2/M19-signed task-annotation admission receipt: the current task annotations are reviewer/adjudicator records bound to already admitted composition evidence. The native natural-language branch, cross-modal joint training, and real Gold corpus remain outstanding acceptance gates.
