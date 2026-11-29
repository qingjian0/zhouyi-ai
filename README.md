# Zhouyi-AI / 类象认知引擎

**证据约束的类象认知与跨领域迁移**  
*Evidence-Grounded Classiang Cognition & Cross-Domain Transfer*

> 研究目标：构建领域无关的类象认知能力，使系统能够从观测中取象、形成和辨析类别、发现关系保持的跨域对应、执行有边界的推类迁移，并根据证据与反例持续修正。CPG-EI、SROK、动态超图和易象状态表征均作为可替换的计算后端或领域知识先验，服务于类象主线。

## 项目状态

- 稳定分支：main（本轮未修改）。
- 研发集成分支：dev（当前唯一研发集成目标）；新成果先在 dev 验收，再决定是否进入 main。
- 已进入 dev：类象关系保持 OOD 基准、易象 M22–M26 模块、卦爻编码状态转移与 M21 配对输入校验，以及 N0.10、M1/M2、CPG-EI 等计算与数据支撑资产。
- 类象认知核心已通过 PR #543 合并；PR #605/#607 建立统一符号闭环与 SROK 结构训练；PR #611/#612 增加监督文本跨度学习、审阅反馈、困难负例训练及三阶关系对照；PR #613 增加证据保真的主动审阅队列。PR #614（精确跨度边界修复）和 PR #616（移除精确短语查表捷径）均已合并到 dev。模型建议仍必须人工审核，不会自动成为 Gold；CI 通过不等于语义能力通过。
- E12-A6/ZPCM：权威事件日志、candidate/evidence/action SQLite 当前状态投影（事务触发器）、digest 校验与原子重建、SQLite scratch 有界重放已进入 dev；启动仍为 O(N) 语义重放，持久化快速 checkpoint、故障压力和 exact-head RSS 验收未完成。
- 近期已合并：PR #517、#519–#521、#523–#530（CPG-EI、N0.10、M1/M2、易象编码及实验审计支撑；#518 已由 #529 重建替代）、#543–#551（类象核心与计算/记忆支撑）、#605–#607、#611–#622（类象闭环、训练、主动审阅、精确跨度修复、移除查表捷径、Gold 准入、E09 快照发布、原生有序关系组合、CPG-EI 互操作及 M58 非路径映射）；更早成果见 Git 历史。
- 已清理重复/过时 PR：#433、#438、#445–#449、#518。M22、M24–M26 文件与测试已在 dev；M23 的 dev 版本比旧 PR 分支更新。#433 的旧聚合分支没有带来 dev 缺失文件，保留的编码转移和配对校验改进已单独移植。
- Gold / 原生模型主线：PR #617（Gold 准入门禁）、PR #606（E09 SQLite 原子快照发布器）、PR #620（原生有序关系组合）、PR #621（原生算子 CPG-EI 互操作）和 PR #622（复用 M58 的证据约束非路径映射）已合并到 dev。#622 精确头 CI #46209435479 的单测、E12-A6 RSS、M2 RSS 和 research detection 均通过；研究矩阵按路径条件跳过。合并提交 `59f8013c6b4ab7ed56e54c1fe6fbb699a8c1b8b1` 的集成工作流 #46213539690 正在执行。上述原型不是通用语言基础模型，尚未用真实古籍 Gold 训练。
- PR #624（仍为 Draft，尚未合并）：沿 #620 原生 SymbolGraph 主线加入非自回归稀疏高阶组合头、NumPy CPU 向量化推理、易象/动态状态上下文适配、证据约束局部反例修正及既有 Gold trainer 集成；另加入固定关系顺序/来源谱系的 held-out context-intervention sensitivity evaluator。最新精确头 `66a4047704693dd01adbe875f4178818614af0cf` 的 Actions [#46225612531](https://github.com/qingjian0/zhouyi-ai/actions/runs/46225612531) 已完成：unit-tests、E12-A6 RSS、M2 RSS、research detection 均成功，research-evaluations 按路径条件跳过。该次 unit-tests 还运行了四尺度文本跨度训练、reviewed-negative 对比训练和标量/NumPy CPU 基准；训练产物均标记为 `synthetic_generated`，只能证明管线 smoke，不是古籍 Gold 或语义泛化。held-out context intervention 的新增测试已包含在该精确头单测中。更早的标量/NumPy基准实测为 GitHub Linux runner 上 5/6 组 NumPy 中位延迟更低，速度比 1.245–2.591x；16维/2关系为0.979x（略慢）。合并提交 #622 的整仓集成工作流 [#46213539690](https://github.com/qingjian0/zhouyi-ai/actions/runs/46213539690) 现已全部必需检查成功。以上工程 CI/合成实验不代表语义准确率、目标设备性能或真实古籍 Gold 验收。
- Omega 模型：PR #618 保留为混合 Transformer/GRU 消融基线，CI 通过仅证明小规模工程冒烟路径，不代表真实语言学习或最终基础模型；不作为类象主线替代架构。
- CI 按变更路径执行必要验证；dev 集成提交仍须通过全量测试。研究评测只在对应研究路径变更时触发。
- 科学边界：合成基准、有限规则语法和声明审计原型不等同于真实古籍 Gold 证据、自然语言能力、因果发现或通用认知能力。

## 核心研究问题

1. **观象与取象**：能否从不同模态和领域的观测中，按任务选择有证据依据的特征、关系、过程与状态？
2. **立类与辨类**：能否从正例、负例和不确定例中形成类别假设，发现边界并识别开放集新类？
3. **比类与映射**：能否发现跨对象、跨关系和跨领域的结构对应，同时区分表面相似与关系保持？
4. **推类与迁移**：能否在明确条件、上下文和有效范围内迁移关系、过程或机制，并拒绝错误类比？
5. **验类与修类**：能否根据证据、反例和任务反馈执行拒绝、限缩、拆分、合并和撤销？
6. **计算支撑**：动态超图、CPG-EI/SROK、并行推演与易象先验能否在类象任务上带来可复现增益？

## 架构边界

- 不宣称完全不使用 Token：Tokenizer/Decoder 可作为外部语言接口；研究重点是内部计算不再以 Token 序列作为唯一基本单元。
- 不把并行预测多个 Token 当作核心创新；离散扩散、非自回归生成和并行解码已有大量研究。
- 类象是主体能力；易象/周易是可插拔领域知识源，不得垄断通用类象边界。
- 不预设任何传统映射天然正确；所有映射必须可学习、可调整、可拒绝，并接受消融验证。
- 类比不等于因果；每条关键推断应记录来源、置信度、反例与验证状态。
- 不预设 CPG-EI 优于 Transformer；必须在相同数据、参数量和计算预算下比较。
- 组合搜索采用稀疏候选与预算约束，避免组合爆炸。

## 文档导航

- [权限、授权与执行限制记录](docs/ACCESS_AND_EXECUTION_LIMITATIONS.md)
- [Classiang Gold 数据准入 v2](docs/CLASSIANG_GOLD_DATASET_ADMISSION_V2.md)
- [Classiang Gold 独立分区训练入口](prototype/classiang_gold_train.py)
- [Classiang 原生关系组合模型与数据隔离架构](docs/CLASSIANG_NATIVE_ARCHITECTURE_V1.md)
- [非自回归稀疏高阶超边组合模型 v1](docs/CLASSIANG_PARALLEL_HYPEREDGE_V1.md)
- [并行稀疏超边 CPU 推理基准](benchmarks/benchmark_classiang_parallel.py)

- [研究总纲与问题定义](docs/RESEARCH_CHARTER.md)
- [数学理论 v0.3](docs/THEORY_v0.3.md)
- [架构设计](docs/ARCHITECTURE.md)
- [易象模块：可检验化设计](docs/YIXIANG_MODULE.md)
- [相关工作与文献](docs/RELATED_WORK.md)
- [2026-11-10 研究增量报告](docs/RESEARCH_FINDINGS_2026-11-10.md)
- [CPG-EI 实验结果审计（2026-11-18）](docs/CPG_EI_RESULTS_AUDIT_2026-11-18.md)
- [实验计划与验收标准](docs/EXPERIMENTS.md)
- [E02 动态超图实验设计](docs/E02_DYNAMIC_HYPERGRAPH.md)
- [E02-A 结果审计与下一阶段协议](docs/E02A_NEXT_RESEARCH_2026-11-10.md)
- [E02-B 三元有限域关系诊断协议](docs/E02B_TERNARY_PROTOCOL.md)
- [E02-B 学习器对照原型](prototype/e02_ternary_learners.py)
- [E02-C 超边生命周期原型](prototype/e02_edge_lifecycle.py)
- [E02-B 三元有限域学习器对照结果](docs/E02B_RESULTS_2026-11-10.md)
- [E02-D 未见规则族归纳基准](prototype/e02_rule_ood.py)
- [E02-D 实验协议](docs/E02D_RULE_FAMILY_OOD.md)
- [E02-D 支持样本量扫描结果](docs/E02D_SUPPORT_SWEEP_RESULTS_2026-11-10.md)
- [E01-B 五种子结果报告](docs/E01B_RESULTS_2026-11-10.md)
- [E01-C 组合 OOD 结果报告](docs/E01C_RESULTS_2026-11-10.md)
- [研究风险与证伪条件](docs/RISKS_AND_FALSIFICATION.md)
- [类象认知主线与工程验收纲领](docs/CLASSIANG_FIRST_PRIORITY_CHARTER.md)
- [统一类象闭环编排 API（含任务条件观测比较）](prototype/classiang_pipeline.py)
- [可复现 SROK 训练入口](prototype/classiang_training.py)
- [类象训练框架：训练路线、数据协议与验收标准](docs/CLASSIANG_TRAINING_FRAMEWORK.md)
- [困难负例对比学习器](prototype/classiang_contrastive.py)
- [类象训练数据格式、运行与验收说明](docs/CLASSIANG_TRAINING_V1.md)
- [可学习类象文本闭环 v1](docs/CLASSIANG_LEARNING_LOOP_V1.md)
- [类象主动审阅队列 v1](docs/CLASSIANG_REVIEW_QUEUE_V1.md)
- [文本特征学习器](prototype/classiang_learning.py)
- [文本学习与类象闭环编排](prototype/classiang_learning_workflow.py)
- [外部视觉区域证据适配器](prototype/classiang_multimodal.py)
- [文本证据跨度 Observation 适配器](prototype/classiang_text_adapter.py)
- [开发路线图](ROADMAP.md)
- [E02-I 关系演化协议（独立于 streaming drift 生命周期实验）](docs/E02I_RELATION_EVOLUTION.md)
- [E02-I 关系演化原型](prototype/e02i_relation_evolution.py)
- [原型代码](prototype/)

## 快速开始（当前原型）

当前原型优先验证组合策略和跨位置组合，不代表完整模型：

```bash
python -m unittest discover -s tests -v
python -m prototype.e01_sparse_composition
python -m prototype.e01_learned_ranker --json
# 训练已标注的 SROK 结构关系数据集
python -m prototype.classiang_training DATASET.json --checkpoint artifacts/classiang-srok.json --report artifacts/classiang-training-report.json
# 从原始文本及审阅跨度标注训练文本特征提议器（格式见 docs/CLASSIANG_LEARNING_LOOP_V1.md）
python -m prototype.classiang_learning TEXT_DATASET.json --checkpoint artifacts/classiang-text.json --report artifacts/classiang-text-report.json
# 为未审阅跨度生成有来源的人工审阅队列（不自动写入 Gold 标签）
python -m prototype.classiang_review_queue TEXT_DATASET.json --checkpoint artifacts/classiang-text.json --output artifacts/classiang-review-queue.json
```

## 研究状态标记

| 标记 | 含义 |
|---|---|
| [事实] | 可由公开文献或可复现实验支持 |
| [假设] | 尚待实验验证的研究假设 |
| [设计] | 当前工程方案，不代表有效性已证实 |
| [结果] | 已执行并记录数据、配置和代码版本的实验结果 |

## 许可与引用

本仓库初始阶段采用 MIT License。若后续引入外部数据集、论文代码或古籍数字化文本，须逐项核查其许可证、来源和引用要求。研究引用见 [RELATED_WORK.md](docs/RELATED_WORK.md)。


## E02-I 关系演化（Persistent Evidence）

本实验独立于主线已有的 E02-I streaming drift lifecycle，研究候选关系与持久关系分别接受 Gate 验证、两窗口确认重配置，以及连续失败退役。当前仅适用于预注册的有限布尔合成场景。
