# Zhouyi-AI / CPG-EI 易象启发式认知架构

**组合并行生成与易象启发式认知架构**  
*Combinatorial Parallel Generation & Epistemic Intelligence*

> 项目目标：研发以易象启发式认知为核心、以动态语义结构和高阶关系组合为基础、以并行候选生成与全局协调为计算机制的新型认知架构。类象发现、关系保持映射、跨域迁移、证据验证和自组织学习是 CPG-EI 的关键认知能力；原生 Classiang 是重要模型实现路线，不取代 CPG-EI 的整体定位。

## 项目定位：CPG-EI 为核心

Zhouyi-AI 的主体是 **CPG-EI（组合并行生成与易象启发式认知架构）**。项目研究目标不是单独构建一个类象分类器，也不是给普通语言模型增加周易知识，而是探索以易象启发式状态表征、动态高阶组合、并行推演、全局协调和自组织学习为核心的新型认知计算体系。

- **CPG（组合并行生成）**：围绕语义单元、关系、角色、状态和约束，生成稀疏、非相邻、高阶组合候选；支持多路径并行提议、共享计算、竞争、协调和预算控制。
- **EI（易象启发式认知）**：把阴阳互补、象数关系、状态变化、时位条件、关系制约及类象映射转化为可学习、可组合、可证伪的状态表征与算子先验；不把传统解释硬编码成不可修正的真理。
- **类象认知**：是 CPG-EI 的核心能力之一，覆盖观象取象、立类辨类、比类映射、推类迁移、证据验证、反例拒绝和结构修订。
- **原生 Classiang 模型**：是将上述认知能力落实为可训练模型的重要实现路线；它必须与 CPG-EI 的组合、并行、易象状态和自组织机制形成统一模型，而不是把整个项目改写为单一类象引擎。
- **语言模型**：允许作为解析器、教师、表达器和对照基线；长期目标是逐步提高 CPG-EI 原生认知与生成路径的独立性，按实验证据决定保留或替换哪些 Transformer 组件。

整体闭环：Observe → Ground → Yixiang State → Sparse/High-order Compose → Parallel Propose → Global Coordinate → Infer → Evidence/Counterexample Check → Self-organize → Learn/Remember → Express。

易象不是不可质疑的固定规则表；类象不是词面相似度；组合不等于因果；并行不等于简单地一次预测多个 Token。所有模块必须通过消融、强基线、真实任务和资源约束验证。

## 项目状态

- CPG-EI 合成研究模型（2026-12-02）：已在有限合成布尔关系任务上完成训练、权重封存、重新加载和样例推理；交付物及精确边界见 [模型交付记录](docs/CPG_EI_TRAINED_MODEL_DELIVERY_2026-12-02.md)。这不是古籍训练模型或通用中文语言模型。

- 稳定分支：main（本轮未修改）。
- 研发集成分支：dev（当前唯一研发集成目标）；新成果先在 dev 验收，再决定是否进入 main。
- 已进入 dev：类象关系保持 OOD 基准、易象 M22–M26 模块、卦爻编码状态转移与 M21 配对输入校验，以及 N0.10、M1/M2、CPG-EI 等计算与数据支撑资产。
- 《老子》传世本候选已完成上游结构审计：ECT-KRP 固定文件含 81 条连续章节记录，已复用既有 M1/M19 队列；Kanripo 主文本样本 `BASEEDITION=tls` 与总目录 `BASEEDITION=ZHW` 不同；KR5 包装语料确认 TLS 来源标记，并与 ECT-KRP 逐章 81/81 对齐，属于同一上游的不同加工，不是独立见证。具体 TLS 来源名称及 ZHW 版本仍未解析。文本是清洗候选，不是外交式转录或 Gold，见 [《老子》来源审计](docs/LAOZI_ECT_KRP_SOURCE_AUDIT_V1.md)。
- Classiang 类象认知能力核心已通过 PR #543 合并；PR #605/#607 建立统一符号闭环与 SROK 结构训练；PR #611/#612 增加监督文本跨度学习、审阅反馈、困难负例训练及三阶关系对照；PR #613 增加证据保真的主动审阅队列。PR #614（精确跨度边界修复）和 PR #616（移除精确短语查表捷径）均已合并到 dev。**数据策略已调整为“宽语料先训练、核心 Gold 再审核”**：普通来源文本可在满足最低来源/许可与数据完整性要求后直接用于无监督预训练；AI 弱标注/候选可用于明确标记的探索性训练；只有核心概念、关键关系和正式能力评测样本才进入严格 Gold 审核。Gold 不再阻塞主模型训练。来源与许可追踪、许可隔离、数据去重和评测集隔离仍须保留；CI 通过不等于语义能力通过。
- E12-A6/ZPCM：权威事件日志、candidate/evidence/action SQLite 当前状态投影（事务触发器）、digest 校验与原子重建、SQLite scratch 有界重放已进入 dev；启动仍为 O(N) 语义重放，持久化快速 checkpoint、故障压力和 exact-head RSS 验收未完成。
- M19 古籍审核链路（2026-12-01）：PR #659 校正《老子》规范见证目录；#660 增加 AI 内容审核与来源权利尽调档案；#661/#662 增加三调用审核执行器、逐调用 fsync 检查点与输出锁；#663 将已完成输出逐字段绑定到固定队列和三条调用日志；#664 已 squash 合并到 dev（`53c857f739c2421de57f2add0391916eec87b14c`），增加所有者显式授权、按许可分组、有界批次和可校验续跑的 M19 执行入口。PR #663 精确头 CI #46665345638 通过；PR #664 精确头 CI #46671393369 通过：2,983 项测试通过、30 项跳过，E12-A6/M2 RSS 和 research detection 成功，research-evaluations 按路径跳过。最新队列 #46671393464 有 16 部 / 756 条 M1 字节证据绑定记录（CC0 535、CC BY-SA 4.0 221），全部仍为 source_unverified；真实 AI 审核、独立评议、M2 Gold span、权利收据、正式 Gold 和训练资格仍为 0。CI 与 AI 预筛不等于真实来源核验或训练准入。
- 近期已合并：PR #517、#519–#521、#523–#530（CPG-EI、N0.10、M1/M2、易象编码及实验审计支撑；#518 已由 #529 重建替代）、#543–#551（类象核心与计算/记忆支撑）、#605–#607、#611–#622（类象闭环、训练、主动审阅、Gold 准入、E09 快照、原生组合及互操作）、#624（稀疏高阶组合头）、#627（原生结构/语言工程基线）、#628（组合学习器梯度回归）、#629（古籍文本优先规范）、#631（15 部上游古籍候选复用与 M1 暂存）；更早成果见 Git 历史。
- 已清理重复/过时 PR：#433、#438、#445–#449、#518。M22、M24–M26 文件与测试已在 dev；M23 的 dev 版本比旧 PR 分支更新。#433 的旧聚合分支没有带来 dev 缺失文件，保留的编码转移和配对校验改进已单独移植。
- Gold / 原生模型主线：PR #617（Gold 准入门禁）、#606（E09 SQLite 原子快照）、#620（原生有序关系组合）、#621（CPG-EI 互操作）、#622（M58 证据约束非路径映射）和 #627（原生结构+UTF-8 byte 语言模型及 Gold-gated 训练入口）已合并到 dev。PR #627 合并提交 `0cbc73fbaf56e911d6f9b3ae03f1d547646410cb`；精确头 `da1d7c4d55c60666de37a1a4a427c560c1386e41` 的原生语言专项 CI #46248124904 与整仓 CI #46248124877 全部成功。该 PR 的初始结构基线当时仍为独立手工梯度；后续 PR #643/#644 已将可微结构镜像、语言/结构/对齐联合梯度、validation 选模、early stopping 和 optimizer checkpoint 恢复合并到 dev。当前真实 Gold 训练结果仍为 0；联合训练的文件级入口与隔离 locked-test evaluator 见 [联合训练运行手册](docs/CLASSIANG_NATIVE_JOINT_RUNBOOK_V1.md)。
- PR #632（M1/M2 原生训练来源权利凭证）已于 2026-11-29 squash 合并到 `dev`，提交 `9192dc648a9b3352f7d4048902862b18fffeb558`。它为 UTF-8 原生语言模型、原生结构模型和 legacy role-binding Gold 训练基线统一接入用途隔离的来源回执；权利覆盖每条 M2 记录实际解析的全部 EvidenceRef，并将权利 JSONL 与 M2 admission 的实际解析字节摘要绑定到训练及 locked-test。合并后 dev push 的整仓 workflow [#46258713574](https://github.com/qingjian0/zhouyi-ai/actions/runs/46258713574) 全部必需 job 成功：2,851 项单元测试（388.03 秒）、E12-A6 RSS、M2 RSS、research detection；research-evaluations 按路径条件跳过。原生专项 [#46258713624](https://github.com/qingjian0/zhouyi-ai/actions/runs/46258713624) 也成功。M2 1k/10k/50k/100k 记录规模峰值 RSS 为 33.24/35.77/38.19/38.23 MB，100k 点查约 0.845 ms、64 条首屏约 28.9 ms、100k keyset 流扫描约 40.25 秒；E12-A6 1k/10k/50k 记录（3k/30k/150k events）峰值 RSS 约 28.91/29.09/29.04 MB，150k events 恢复约 7.13 秒。以上是 GitHub Linux fresh-process 合成基准，不是目标设备或生产负载保证。此凭证是可审计的人审声明，不是审查者身份的密码学证明，也不会自动清除任何真实古籍来源。独立 manifest-v2 Gold 文本训练与低层 graph+labels CLI 的权利边界另由 [#634](https://github.com/qingjian0/zhouyi-ai/issues/634) 跟进。
- PR #624 已合并到 `dev`（合并提交 `53392b0e90131edf8aa7cca5e6b9fc60604f514b`）：加入非自回归稀疏高阶组合头、NumPy CPU 向量化前向、易象/动态状态上下文适配、证据约束反例修正及 held-out context-intervention sensitivity evaluator。合并前精确头 `559282ca7a149d56ded1d1cc82e71099e8acef51` 的 Actions [#46230939550](https://github.com/qingjian0/zhouyi-ai/actions/runs/46230939550) 中 unit-tests、E12-A6 RSS、M2 RSS 和 research detection 全部成功；research-evaluations 按路径条件跳过。该模型仍是研究学习器，不是完成的 CPG-EI 生成器或通用基础模型；真实古籍 Gold、强基线对照、目标设备性能和 A–F 科学验收仍未完成。
- Omega 模型：PR #618 保留为混合 Transformer/GRU 消融基线，CI 通过仅证明小规模工程冒烟路径，不代表真实语言学习或最终基础模型；不作为类象主线替代架构。
- Stage B 古籍候选：PR #629/#631 已建立 UTF-8 文本优先规范和上游复用。15 部候选中，7 部 Gujilab 候选已暂存至 M1（524 文档、657 证据块、1,699,629 UTF-8 字节）；7 部 Cinaclassics 因许可待核验隔离，十翼因 CC BY-NC-SA 4.0 隔离。正式 Gold 准入仍为 0；候选入库不等于底本、转录、版权和人工审定通过。周易原始候选另发现 69 条记录中存在 `zhouyi#2` 坤/屯合并、`zhouyi#68` 屯重复及五篇十翼层次内嵌，缺少版本/见证本/页码字段，已形成 [源数据质量审计](docs/ZHOUYI_UPSTREAM_SOURCE_AUDIT_V1.md)，不得直接升格 Gold。
- CI 按变更路径执行必要验证；dev 集成提交仍须通过全量测试。研究评测只在对应研究路径变更时触发。
- 科学边界：合成基准、有限规则语法和声明审计原型不等同于真实古籍 Gold 证据、自然语言能力、因果发现或通用认知能力。

## Classical Core-16 古籍来源映射

- [核心十六典籍 GitHub 来源映射](data/classical_core16_source_map_v1.json)：固定上游仓库、提交、原文路径、许可声明与文本层边界；《史记》已由《淮南子》替代。《春秋》经文可从固定版本的 ECT-KRP《左传》记录中按明确的“经／传”标记分离，公羊传、穀梁传作为独立传本保留。该映射是候选来源登记，不代表 Gold 或训练准入。
- [核心十六典籍固定提交与版本核验](data/classical_core16_integrity_report_v1.json)：16/16 候选路径存在且格式可解析；对照 Kanseki 目录后，4 部找到非四库来源描述，5 部当前候选明确为四库文渊阁本并排除，《道德经》有待解析的非四库谱系线索，其余6部底本/见证未证实；权利仍未核实，当前无任何典籍获准 Gold 或训练。
- [易学、河洛与类象补充典籍优先级](docs/YIXIANG_CLASSICAL_SUPPLEMENT_V1.md)：独立于 Core-16 的小型高价值补充层；明确典籍用途、经传注疏分层、河洛材料的来源处理和后续版本/权利核验门槛，不预先宣称已找到可用底本。
- [易学补充典籍来源候选与版本审计](data/yixiang_supplement_source_candidates_v1.json)：固定《太玄经》《京氏易传》《皇极经世》的 Kanripo 文本提交与文件摘要；登记《焦氏易林》明嘉靖刊本馆藏影像候选；明确四库排除项、版本链冲突及权利/Gold 阻塞。
- [易学、河洛补充典籍来源核验记录](docs/YIXIANG_CLASSICAL_SOURCE_AUDIT_2026-12-05.md)：整合馆藏目录、非四库版本、Git 固定提交和逐项阻塞状态。

### 原文候选来源与底本约束

**禁止使用《四库全书》版本及来源不明、混有四库本的聚合语料。** 当前核心十六的候选来源见 [来源映射](data/classical_core16_source_map_v1.json)，逐部固定仓库与提交版本，并明确标注版本/权利待核验状态。

注意：当前 `prototype/upstream_classical_corpus.py` 的部分既有映射仍指向已排除的 gujilab 聚合语料，**不得直接用该适配器采集核心十六**。须先逐部核验来源映射中的具体底本，确认并留存证据证明其不是四库本，再执行候选采集。任何候选文本在底本、来源和文本权利核验完成前，不得进入 Gold 或训练集。

- [《太玄经》《京氏易传》固定文本结构审计](docs/CLASSICAL_TEXT_STRUCTURE_AUDIT_2026-12-05.md)：已读取固定 commit 的 15 个文件，记录卷次、页标、混合文本层及待核验问题；不代表 Gold/训练准入。
- [古籍不可变原文跨度 Schema](schemas/classical-source-span.schema.json)：定义原文跨度、Git 来源定位和权利/准入状态，并与既有类象语料、词汇出现 Schema 衔接。
- [古籍文本结构机器审计](data/classical_text_structure_audit_2026-12-05.json)：逐文件记录 blob SHA、卷次、页标及结构计数。
- [首批原文跨度拆分试点](data/classical_text_span_pilot_v1.jsonl)：《太玄经》卷一与《京氏易传》上卷的 6 条原文/注文/符号候选 span，保留 Git blob、行号和 UTF-8 字节偏移；全部未准入 Gold/训练。
- [卷一/上卷逐行原文索引](data/classical_text_line_inventory_v1.jsonl)：《太玄经》卷一 658 条、《京氏易传》上卷 410 条，共 1,068 条逐行 span，逐条绑定来源 blob、页标、行号和 UTF-8 byte range；混合层默认标为 uncertain，不把行级索引冒充正文注释拆分。
- [京氏易传上卷卦象索引](data/jing_shi_yi_juan_shang_hexagram_index_v1.jsonl)：从 30 个卦符行提取符号、上下卦标识和卦名候选，全部回链原始行与页标；仅为结构候选，尚未做影印核验或 Gold 准入。

## CPG-EI 核心研究问题

1. **观象与取象**：能否从不同模态和领域的观测中，按任务选择有证据依据的特征、关系、过程与状态？
2. **立类与辨类**：能否从正例、负例和不确定例中形成类别假设，发现边界并识别开放集新类？
3. **比类与映射**：能否发现跨对象、跨关系和跨领域的结构对应，同时区分表面相似与关系保持？
4. **推类与迁移**：能否在明确条件、上下文和有效范围内迁移关系、过程或机制，并拒绝错误类比？
5. **验类与修类**：能否根据证据、反例和任务反馈执行拒绝、限缩、拆分、合并和撤销？
6. **整体认知架构**：易象状态、动态组合、并行推演、证据协调和自组织学习能否在统一模型中形成可训练、可验证的闭环？

## 架构边界

- 不宣称完全不使用 Token：Tokenizer/Decoder 可作为外部语言接口；研究重点是内部计算不再以 Token 序列作为唯一基本单元。
- 不把并行预测多个 Token 当作核心创新；离散扩散、非自回归生成和并行解码已有大量研究。
- CPG-EI 是项目主体架构；类象认知是关键能力之一，易象启发式状态与算子是核心研究机制，传统知识来源仍须区分证据、假设和可学习先验。
- 不预设任何传统映射天然正确；所有映射必须可学习、可调整、可拒绝，并接受消融验证。
- 类比不等于因果；每条关键推断应记录来源、置信度、反例与验证状态。
- 不预设 CPG-EI 优于 Transformer；必须在相同数据、参数量和计算预算下比较。
- 组合搜索采用稀疏候选与预算约束，避免组合爆炸。

## 文档导航

- [仓库结构与研发导航](docs/REPOSITORY_MAP.md) — 目录职责、核心模块入口、数据分层、分支/PR/CI 整理规则。

- [权限、授权与执行限制记录](docs/ACCESS_AND_EXECUTION_LIMITATIONS.md)
- [M19 有界 AI 古籍审核执行手册](docs/M19_AI_REVIEW_EXECUTION_V1.md)
- [历史：Classiang Gold 数据准入 v2（已废弃）](docs/CLASSIANG_GOLD_DATASET_ADMISSION_V2.md)
- [Classiang Gold 分级准入 G1/G2/G3 v1](docs/CLASSIANG_GOLD_ADMISSION_TIERS_V1.md)
- [Classiang Gold 独立分区训练入口](prototype/classiang_gold_train.py)
- [Classiang 原生关系组合模型与数据隔离架构](docs/CLASSIANG_NATIVE_ARCHITECTURE_V1.md)
- [原生 Classiang 结构/语言模型 E 阶段契约](docs/CLASSIANG_NATIVE_FOUNDATION_MODEL_E_V1.md)
- [原生语言 Gold-gated 训练入口](docs/CLASSIANG_NATIVE_LANGUAGE_TRAINING_V1.md)
- [周易上游原始文本质量审计](docs/ZHOUYI_UPSTREAM_SOURCE_AUDIT_V1.md)
- [《老子》传世本上游来源审计](docs/LAOZI_ECT_KRP_SOURCE_AUDIT_V1.md)
- [非自回归稀疏高阶超边组合模型 v1](docs/CLASSIANG_PARALLEL_HYPEREDGE_V1.md)
- [并行稀疏超边 CPU 推理基准](benchmarks/benchmark_classiang_parallel.py)

- [研究总纲与问题定义](docs/RESEARCH_CHARTER.md)
- [数学理论 v0.3](docs/THEORY_v0.3.md)
- [架构设计](docs/ARCHITECTURE.md)
- [易象模块：可检验化设计](docs/YIXIANG_MODULE.md)
- [相关工作与文献](docs/RELATED_WORK.md)
- [2026-11-10 研究增量报告](docs/RESEARCH_FINDINGS_2026-11-10.md)
- [CPG-EI 实验结果审计（2026-11-18）](docs/CPG_EI_RESULTS_AUDIT_2026-11-18.md)
- [CPG-EI 合成基准审计（2026-12-02）](docs/CPG_EI_SYNTHETIC_BENCHMARK_AUDIT_2026-12-02.md)
- [CPG-EI 合成研究模型交付（2026-12-02）](docs/CPG_EI_TRAINED_MODEL_DELIVERY_2026-12-02.md)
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
- [Classiang 类象认知子系统与工程验收纲领](docs/CLASSIANG_FIRST_PRIORITY_CHARTER.md)
- [CPG-EI 项目定位与收敛路线](docs/CPG_EI_PROJECT_DIRECTION_V1_2026-12-04.md)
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


## CPG-EI 原生认知纵向切片（最小验收）

在仓库根目录执行以下单条命令，可运行易象/SROK → CSG-GCR → 原生 Classiang → E09/E12-A6 的最小集成测试。测试包含真实原生模型入口、E09 Observation/PredictionCommit/EvidenceReveal、E12-A6 持久化，以及 E12 写入失败后的幂等恢复：

```bash
python -m pip install "cryptography>=42,<47" "numpy>=1.26,<3" && python -m unittest tests.test_cpg_ei_native_cycle tests.test_cpg_ei_native_lifecycle tests.test_classiang_native_interop tests.test_e09_authority_services -v
```

这条命令验证的是工程集成契约，不代表 CPG-EI 已具备通用认知能力。

LOCKED_TEST 的读取现由 `E09EvidenceReadService` 与 `E09EvidenceAccessServer` 控制，复用现有 Linux `SO_PEERCRED` UDS 传输：服务端按内核 peer UID 映射服务端持有的 workload credential，不接受请求体自报角色；Learner 仅可读 TRAIN，Selector 可读 TRAIN/GATE_DEV，Evaluator 可读全部 split；返回的仅是脱敏 E12-A6 Evidence DTO。跨 UID 测试验证 learner 进程可经 IPC 读取 SUPPORT、不能读取 LOCKED_TEST，且无法直接读取 E09 SQLite 文件。

生产部署必须把 `E09EvidenceAccessServer` 放在独立 Authority 服务进程/服务账户中，E09 数据目录设为 0700、数据库文件设为 0600，并按授权 UID/组配置 UDS 目录与 socket 权限。原生 cycle runner 不会自行启动或管理该系统服务；部署侧仍须配置实际 workload credential 与 UID 映射。

## 快速开始（当前原型）

当前原型优先验证组合策略和跨位置组合，不代表完整模型：

```bash
python -m unittest discover -s tests -v
python -m prototype.e01_sparse_composition
python -m prototype.e01_learned_ranker --json
# 训练已标注的 SROK 结构关系数据集
python -m prototype.classiang_training DATASET.json --checkpoint artifacts/classiang-srok.json --report artifacts/classiang-training-report.json
# 仅对 synthetic: 来源命名空间中的合成夹具运行通用研究学习器
python -m prototype.classiang_learning TEXT_DATASET.json --input-profile synthetic_fixture --checkpoint artifacts/classiang-text.json --report artifacts/classiang-text-report.json
# 历史/来源文本必须通过 schema-v3 来源权利清单和独立 Gold trainer，不可绕过授权门控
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
