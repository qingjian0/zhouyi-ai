# 类象原生认知、计算与训练架构 v1

状态：设计契约（不是能力验收报告）  
目标分支：`dev`  
实现分支：`feat/classiang-native-core-v1`

## 0. 设计决策

Zhouyi-AI 的核心不是把类象标签附加到语言模型，也不是把 Transformer 换一个名称。核心计算对象是带证据、上下文、适用域和版本的**象—关系—过程结构**。系统以结构化对象和关系组合为基本计算单位；文本 token、图像 patch、音频帧仅属于外部模态编码接口。

核心架构分为三个共同设计、不可互相替代的部分：

1. **类象认知架构**：观象、取象、立类、比类、推类、验类、修类。
2. **类象计算架构**：象元、关系边/超边、角色绑定、组合算子、约束传播、候选搜索、证据门控、状态记忆。
3. **类象训练框架**：证据监督、正反对照、关系保持、组合泛化、反例修订、拒绝校准、持续学习和可复现实验。

不得以自洽分数替代外部证据，不得把相关性/结构对应升级为因果等价，不得将模型生成标签直接写入 Gold。

## 1. 原生表示：象元（Image-Concept Unit）

每个象元是一个可版本化的、具有证据来源的结构对象，至少包含：

- 稳定 ID、schema 版本、对象版本、生命周期状态；
- 观察对象/事件 ID、领域、任务目的和上下文；
- 多维属性：形态、属性、功能、关系、过程、时空、势态、整体；
- 角色与部分—整体结构；
- 证据引用、来源族、原文跨度/外部观测定位、许可状态；
- 不确定性、适用条件、有效范围和反例；
- 与其他象元的显式关系及关系方向、角色、时间和条件。

八个维度是可多选的观察切面，不是互斥类别，不构成先验真理。象元不要求必须有文本 embedding；可同时拥有符号字段、稀疏特征和可学习连续表征。

## 2. 原生关系与组合

关系不是简单的向量相似度。关系结构至少表示：

- relation type 与方向/对称性；
- 有序角色（source、target、agent、patient 等可扩展角色）；
- 二元边或多元超边；
- 时序、上下文、条件和作用范围；
- 证据与反例；
- 结构置信和校准状态。

组合操作定义为受约束的结构构造，而非拼接 token：

- **绑定**：把对象填入关系角色；
- **组合**：连接共享对象/角色兼容的关系结构；
- **投影**：在任务条件下选择相关子结构；
- **匹配**：计算角色、关系、过程与约束保持程度；
- **推演**：从已验证结构生成有限候选后果；
- **反证**：查找违反结构约束或预测后果的证据；
- **修订**：局部限缩、拆分、合并、降权、撤销或保留未知。

任何搜索必须有候选数、深度、时间/内存预算；超预算时返回截断状态，不得伪称穷举完成。

## 3. 认知闭环

`observe → select_aspect → form_class → compare → infer/transfer → verify → revise`

- 输入适配器只负责转换和定位，不替来源背书。
- 取象输出必须保留被选、被排除和未评分特征。
- 立类必须有正例、明确负例和未知例的区别。
- 比类输出角色映射、共享结构、差异及不可映射部分。
- 推类必须声明前提、条件和有效范围。
- 验类必须执行证据、反例、预测后果与冲突门控。
- 修类必须产生新版本和事件；证据不足则弃权。

认知阶段可回退：新证据可以要求重做解析、取象或映射，不允许把早期假设固化为事实。

## 4. 计算架构

计算核心由以下 backend-neutral 协议组成：

1. `SymbolStore`：对象、象元、关系、证据和版本的权威结构存储。
2. `FeatureProjector`：将多模态编码器输出转换为带来源的候选属性。
3. `RoleBinder`：执行类型/角色约束绑定。
4. `CompositionEngine`：生成稀疏、有界的关系组合候选。
5. `StructureScorer`：评分角色一致、关系保持、过程约束和证据支持。
6. `ConstraintPropagator`：执行冲突检测、约束传播与不确定性更新。
7. `EvidenceGate`：拒绝来源不明、证据冲突或超出适用范围的结论。
8. `RevisionController`：维护版本、反例、撤销和可重放修订事件。
9. `Scheduler`：按任务预算分配候选计算，可并行评估互相独立的路径。

核心语义与算子定义不得依赖某个深度学习框架。训练后端可选 PyTorch 等张量库，但不得引入 Transformer self-attention 作为核心推理路径。允许外部语言模型充当可替换输入/输出适配器，且必须单独报告其能力贡献。

## 5. 学习与训练架构

训练对象不是只有下一个 token，而是结构化类象能力：

- 证据跨度与属性提议；
- 任务条件取象；
- 象元/类别边界；
- 角色绑定与关系结构；
- 关系保持映射；
- 组合候选排序与组合泛化；
- 预测后果与反例识别；
- 未知检测、弃权与置信校准；
- 增量更新及旧域能力保持。

训练目标按可用监督组合：证据定位损失、正负边界损失、角色分配损失、关系结构损失、组合一致性损失、反例排序损失、校准损失及防遗忘正则。每个损失必须有独立可解释的标签来源与消融实验。纯粹的内部自一致性只能作为辅助正则，不能成为唯一学习信号。

数据集必须包含来源 ID、来源族、group ID、许可、标注者/仲裁状态、证据位置和 schema 版本。切分按来源族/对象族/关系模板族隔离；锁定测试标签不能进入训练或阈值选择。未标注不等于负例。

## 6. 模型形态与生成

第一代模型采用**关系结构驱动、组合式、非自回归候选推演**：并行产生有限的象元/关系候选，通过角色绑定和证据约束组合，再进行验证和排序。它不以 token-by-token 自回归作为内部认知机制。

语言生成是结构化结果的渲染过程：先形成可审计的结构结论，再由输出适配器表达为自然语言/JSON/代码。若语言接口使用外部模型，评测必须区分“原生类象核心结果”和“外部语言模型润色结果”。

这并不意味着禁止 tokenizer 或文本解码器；它们是 I/O 组件，不是核心认知计算单元。

## 7. MVP 垂直切片

第一条可验收路径：

`reviewed observation → evidence-bound aspect proposals → native symbol/role graph → bounded composition → structural inference → counterexample gate → versioned revision → report`

验收必须提供：

- clean-checkout 安装和运行命令；
- 确定性单元测试及端到端测试；
- 至少一个可复现的合成结构任务；
- 至少一个有许可、来源可追溯的真实任务集；若真实 Gold 不足，必须明确标记真实能力验收未通过；
- 同输入下的简单基线、消融和预算匹配对照；
- 组合 OOD、关系反转、表面相似但结构错误、低表面相似但结构保持、未知拒绝和反例局部修订测试；
- 数据摘要、配置、随机种子、代码 commit SHA、参数量、运行时和峰值资源。

## 8. 明确不算完成的情况

- 只有架构文档、接口空壳或随机权重；
- 只会输出文本或记忆训练样本；
- 只在合成数据上高分；
- 只用内部自一致性目标训练；
- 将人工提供的特征当成模型自主感知；
- 将关系相似当成语义/因果等价；
- 将 Transformer/外部 LLM 的输出能力算作原生核心能力；
- 仅有 CI 通过而没有能力评测。

## 9. 与现有项目资产的关系

现有 `classiang_engine.py`、`classiang_pipeline.py`、文本跨度学习器、对比学习器、SROK/CPG-EI、动态超图和易象状态模块均保留为可替换的基线/候选后端。先用统一数据契约接入并做消融；若不能提升类象任务指标，不因历史投入而保留为核心路径。

本设计不废弃既有 CPG-EI 研究，也不预设其已胜出。CPG-EI、SROK、易象先验必须在相同数据拆分、计算预算和指标下接受验证。

## 10. 状态声明

本文定义目标架构和实现约束，不证明模型已实现或能力已成立。实现状态以代码、测试、数据和精确 commit 为准。

## 11. 认知引擎到原生图的适配器

`prototype/classiang_native_adapter.py` 将现有证据约束类形成引擎接入原生符号图：

- 输入为已验证的 `Observation`、可选的 `ClassHypothesis` 和显式证据目录；
- 观察主体、观察属性、类别假设、必需属性和负边界分别映射为符号；
- `has_aspect`、`class_requires_aspect`、`class_excludes_boundary` 等关系保留角色方向和证据引用；
- 显式矛盾必须单独提供逐项证据映射；缺少映射、证据缺失或未审核证据均失败关闭；
- 适配器不生成证据元数据、不推断语义等价，也不把未评分属性当成负例。

最小示例：

```python
from prototype.classiang_native_adapter import observation_to_symbol_graph

graph = observation_to_symbol_graph(
    observation,
    evidence_catalog,  # {evidence_id: reviewed EvidenceRef}
    hypothesis=class_hypothesis,
)
graph.validate()
```

这一步打通了现有类形成/反例边界与原生计算图的数据通路；它仍然是人工/上游提供属性候选的结构适配，不代表模型已经自主感知或端到端学习类象。

## 12. 认知循环到原生计算的统一入口

`prototype/classiang_native_pipeline.py` 提供 `run_native_classiang_cycle`：

1. 调用现有 `run_classiang_cycle` 执行取象、立类、成员评估及可选反例修订；
2. 将查询观察和当前有效类别假设投影为带来源的原生符号图；
3. 执行有界关系组合并保留候选证据链；
4. 可选地用已训练且词表兼容的原生评分器排序。

它不自动生成证据、不绕过人工审核，也不会将结构匹配升级为语义或因果结论。若类别假设的证据未出现在证据目录中，适配过程直接失败。

## 13. Gold 文本数据到原生训练图

`prototype/classiang_native_dataset.py` 只接受 Gold manifest v2：train、dev、locked_test 必须为三个物理隔离文件。完整准入验证在独立子进程运行；导出进程只读取所请求的 train 或 dev 文件，不打开其他分区；locked-test 仅允许以 `--graph-only` 模式在独立进程导出证据绑定的特征图，永不生成 CompositionLabel 或训练标签文件：

```bash
python -m prototype.classiang_native_dataset path/to/manifest.json \\
  --graph-out artifacts/native-train-graph.json \\
  --labels-out artifacts/native-train-labels.jsonl \\
  --report-out artifacts/native-dataset-report.json

Locked-test 特征图使用独立进程生成（不会创建 labels JSONL）：

```bash
python -m prototype.classiang_native_dataset path/to/manifest.json \\
  --split locked_test --graph-only \\
  --graph-out artifacts/native-locked-test-graph.json \\
  --report-out artifacts/native-locked-test-graph-report.json
```

该模式仅构建含来源证据的特征图，不生成关系对标签或训练候选；输出图必须与
train/validation 图分开保存。训练进程不读取该文件，只有独立预检和封存后
的 locked-test evaluator 可以读取。
```

Locked-test 特征图必须由隔离进程单独生成：

```bash
python -m prototype.classiang_native_dataset manifest.json \\
  --split locked_test --graph-only \\
  --graph-out artifacts/classiang-native-locked-test-graph.json \\
  --report-out artifacts/classiang-native-locked-test-graph-report.json
```

该命令只输出图结构及其证据元数据，不写 labels JSONL；训练入口只接收
train/validation 图。locked-test 图交给独立预检进程验证、哈希封存，再由
检查点封存后的 evaluator 读取。

也可以使用隔离编排入口一次完成数据准备和训练：

```bash
python -m prototype.classiang_native_train path/to/manifest.json \\
  --checkpoint artifacts/classiang-native-role-binding.json \\
  --training-report artifacts/classiang-native-training-report.json
```

该命令分别启动 train 与 dev 数据准备子进程。导出器使用 v2 manifest 的 `datasets.train` 或 `datasets.dev` 项，并在打开所选文件前后验证 SHA-256。**当前 exporter 只产生弱共现候选，不产生人工仲裁的关系对标签，因此编排器会在启动学习器前 fail-closed，不会生成模型检查点。** 只有接入独立审核的 relation-pair compatibility annotations、且 train/dev 均满足准入契约后，才允许启动学习器；locked-test 标签永不传入学习器。

当前第一版监督语义明确限定为：

- 候选正例：同一记录中共同标注的两个正向类象属性；两条关系共享同一个 observed subject。该共现只表示同一记录内共同出现，不等价于人工确认两者可组合。
- 候选负例：同一 source family 中来自两个不同观察记录的正向属性配对；两条关系具有相同的 has_aspect 类型，但指向不同 observed subject。不同记录不构成语义不兼容的证据。

正负候选共享基础关系类型，因此不能仅凭 has_aspect / negative-marker 关系类型读取候选来源。它们的标签来源只是采样规则，不是 Gold。所有候选均以 `reviewed: false`、`label_basis: weak_cooccurrence_proxy` 导出，训练器明确拒绝此类标签。证据 ID 包含 observation ID，避免同一来源内不同记录的相同字符偏移发生碰撞。train 与 dev 分别导出，locked-test 记录不会进入任何学习器输入。

**重要限制：当前负例不是经过语义仲裁的 hard negative。** 它只是从同一来源族的不同 observation 中抽取关系对。正例共享 observed subject，负例不共享 observed subject，因此 shared-subject overlap 与标签完全混杂。模型可以只学习“关系对是否共享主体”而不学习类象兼容性或组合规律。当前数据只能用于验证数据管线和结构特征的可学习性，不得作为类象组合能力的证据。

下一阶段必须在 Gold schema 中加入独立人工审核的 relation-pair compatibility annotation（positive / explicit-negative / unknown，带 reviewer、adjudication、证据和条件范围），并按 source family、对象族和关系模板族隔离切分。只有这类独立标签才可用于组合泛化训练；跨记录抽样只能作为未标注候选，不得自动赋负标签。真实任务能力仍需独立 Gold、OOD、反事实和反例评测证明。


## 14. 当前可执行训练接口

当前实现包含两个层级：

- **结构基线评分器**：确定性逻辑回归，输入为五项显式结构描述特征。
- **原生角色绑定学习器**：学习象元类型、属性键/值、关系类型和角色的向量表征，通过关系—角色绑定能量与可学习的共享象元交互项对组合进行评分，不依赖 token 自注意力。

角色绑定学习器仍是小规模实验模型：它的输入属性来自已构造的符号图，不具备自主感知或通用语义理解能力；关系算子也尚未覆盖高阶过程、时序和反事实推演。当前 exporter 的 shared-subject 结构与标签混杂，训练报告必须输出该捷径诊断；验证报告同时输出符号类型、属性键和值的词表覆盖率，避免部分 OOV 被静默忽略后误读分数。

训练输入由两个文件组成：

- **图结构 JSON（schema_version: 1）**：包含 `evidence`、`symbols`、`relations` 三个数组，字段对应 `prototype/classiang_native.py` 中的数据结构。
- **标签 JSONL**：每行一条经审核的组合样本，字段包括 `example_id`、`group_id`、`source_family`、`relation_ids`、`evidence_ids`、二元标签 `label` 和 `reviewed: true`。

标签证据必须覆盖所引用关系的全部证据，且只能属于声明的来源族。训练/验证按来源族隔离，同一关系 ID 不允许跨越两个集合。至少需要两个来源族，并且训练集必须同时包含正例和负例。

运行命令：

```bash
python -m prototype.classiang_native_learning graph.json labels.jsonl \
  --model role-binding --dimension 16 \
  --checkpoint artifacts/classiang-role-binding.json \
  --report artifacts/classiang-role-binding-report.json
```

报告包含随机种子、来源族切分、混淆矩阵、准确率、精确率、召回率、Brier 分数，以及图结构、标签和检查点的 SHA-256 摘要。使用 --model linear 可运行结构基线。模型分数只表示结构兼容性排序；高分不证明语义同一、类比有效或因果关系成立。

该学习器与认知引擎适配器只是后续原生角色/关系参数化表示、多目标组合学习、拒答校准和独立 OOD 基准的起点。不得将其称为 Zhouyi-AI 基础模型。


## Composition-pair annotation schema (v1)

Composition-pair labels are distinct from evidence review: reviewed evidence does
not mean the relation-pair compatibility judgment has been reviewed. Gold JSONL
rows declare `label_basis: "human_reviewed_pair"`, `reviewed: true`,
`reviewer_id`, `adjudication_id`, `scope`, `conditions`, and evidence-bound
`relation_ids` / `evidence_ids`. Labels are `positive`, `explicit_negative`,
or `unknown`; unknown is retained for audit but excluded from loss and metrics.
Automatically generated co-observation candidates use
`label_basis: "weak_cooccurrence_proxy"` and `reviewed: false`; the normal
trainer rejects them. They must never be represented as Gold.


Example Gold JSONL row (one JSON object per line):

```json
{
  "annotation_schema_version": 1,
  "example_id": "pair-0001",
  "group_id": "source-group-01",
  "source_family": "family-01",
  "relation_ids": ["relation-a", "relation-b"],
  "evidence_ids": ["evidence-a", "evidence-b"],
  "label": "positive",
  "reviewed": true,
  "label_basis": "human_reviewed_pair",
  "reviewer_id": "reviewer-identifier",
  "adjudication_id": "adjudication-record-identifier",
  "scope": "the stated domain and task",
  "conditions": ["unconditional"]
}
```

Use `explicit_negative` for an independently adjudicated incompatibility and
`unknown` when evidence is insufficient or scope-dependent. The training
loader preserves unknown annotations for audit but excludes them from the
objective. Supply separate train and dev JSONL files through
`--train-gold-labels` and `--dev-gold-labels`; the pipeline validates each
against its corresponding generated graph and rejects weak candidate labels.


## 15. Strict M19 → M1 → M2 native Gold admission

The native trainer no longer treats a reviewed pair JSONL row as sufficient
proof of historical-text Gold. Every train and dev label must have a matching
admission JSONL record and pass the executable adapter in
`prototype/classiang_native_admission.py`.

The orchestration command requires all five inputs together:

```bash
python -m prototype.classiang_native_train path/to/manifest.json \
  --train-gold-labels train-gold.jsonl \
  --dev-gold-labels dev-gold.jsonl \
  --m1-evidence-db evidence.sqlite3 \
  --train-gold-admission train-admission.jsonl \
  --dev-gold-admission dev-admission.jsonl \
  --checkpoint artifacts/classiang-native-role-binding.json \
  --training-report artifacts/classiang-native-training-report.json
```

Each admission JSONL line has this top-level shape:

```json
{
  "example_id": "pair-0001",
  "m19": {
    "case_id": "case-0001",
    "claim_kind": "taxonomic_similarity",
    "independence_group": "work:example",
    "source": {
      "source_status": "critical_edition",
      "work_id": "work-id",
      "edition_id": "edition-id",
      "witness_id": "witness-id",
      "locator": "卷/篇/段",
      "transcription": "经核验的原文",
      "verification_refs": ["scan:page-1"],
      "verified_by": ["source-verifier"],
      "verification_note": "影印页与转录逐字核对"
    },
    "annotations": [],
    "adjudication": {}
  },
  "m19_reference_map": {
    "scan:page-1": {
      "document_id": "m1-document",
      "chunk_id": "m1-chunk",
      "content_sha256": "64 lowercase hex characters",
      "byte_start": 0,
      "byte_end": 64,
      "source_version": "manifest-sha256:..."
    }
  },
  "native_evidence_map": {
    "native-evidence-id": [
      {
        "document_id": "m1-document",
        "chunk_id": "m1-chunk",
        "content_sha256": "64 lowercase hex characters",
        "byte_start": 0,
        "byte_end": 64,
        "source_version": "manifest-sha256:..."
      }
    ]
  },
  "m2": {
    "case": {
      "case_id": "case-0001",
      "domain": "classical",
      "expected_units": [
        {"kind": "CONCEPT", "canonical_key": "concept:example", "role_bindings": []}
      ]
    },
    "split": "train",
    "source_lineage_ids": ["work-id", "edition-id", "witness-id"],
    "evidence_refs": [],
    "annotation_status": "ADJUDICATED",
    "gold_evidence_spans": []
  }
}
```

The abbreviated arrays/objects above must be populated with the full M19 DTO
fields and actual M1/M2 records; empty annotations, adjudication, references,
or spans are not admissible. For the dev file, the M2 split value is
`validation`. The M19 reference map must cover source-verification evidence,
both reviewers' evidence, and final-adjudication evidence. The native evidence
map must cover every evidence ID used by the pair and its selected relations.
Every mapped M1 reference must be present in the M2 record and have at least
one Gold byte span.

At runtime the adapter reconstructs the typed M19 and M2 records, runs
`assess_review_packet()`, resolves each M1 reference through
`SQLiteEvidenceRefResolver`, and runs `verify_gold_evidence_spans()` against
the configured SQLite database. Caller-provided receipt strings are ignored.
The native label's reviewer and adjudicator identities must match the M19
reviewer set and final adjudicator. Final accept/reject decisions must agree
with positive/explicit-negative labels; conditional acceptance must carry its
scope conditions. Unknown remains auditable and is excluded by the learner.

The train/dev admission files are checked for M2 case, source-lineage, and M1
document leakage before learning. This is a structural admission gate, not
proof that the human annotations are correct. Real source licensing, scan
verification, reviewer independence, and annotation quality remain external
governance responsibilities. The repository's current candidate corpus is
still unreviewed, so no real historical-text training claim is made.


## 16. Native relation-composition review queue

The existing `classiang_review_queue.py` ranks unreviewed text spans. Native
relation combinations require a separate candidate generator because the
annotation target is a set of graph relations, not a token span. The companion
`prototype/classiang_native_review_queue.py` reuses the native graph and emits
deterministic, label-agnostic pair tasks:

```bash
python -m prototype.classiang_native_review_queue graph.json \
  --output artifacts/native-relation-review-queue.json \
  --max-items 500 \
  --max-per-source-family 50 \
  --max-per-relation 10
```

The generator only pairs relations whose evidence is reviewed and belongs to
the same source family. It preserves relation roles, conditions, context,
source locators, and the union of native evidence IDs. Unreviewed evidence is
excluded; mixed-family relation evidence is excluded. Candidate generation
does not assign a positive, negative, or unknown label. Each item starts as
`pending_independent_review` / `not_gold`.

The queue is an annotation worklist, not an M19 packet and not a training
dataset. Annotators must independently complete the M19 source verification,
two reviewer records, and distinct adjudication; the final decision and
scope conditions must then be encoded into the native Gold label. The exact
M1 EvidenceRef mapping and M2 byte spans are still mandatory, and the existing
`classiang_native_admission.py` gate remains the only path into Gold training.


## 17. M19 adjudication import for native relation pairs

```bash
python -m prototype.classiang_native_annotation_import graph.json \
  artifacts/native-relation-review-queue.json \
  adjudicated-m19-m1-m2.jsonl \
  --labels-out artifacts/native-gold-labels.jsonl \
  --admission-out artifacts/native-gold-admission.jsonl
```

The importer binds each completed annotation to an existing `review_item_id`
and verifies the queue digest before accepting it. Each adjudication JSONL row
must contain:

- `review_item_id`: an item from the exact generated queue;
- `m19`: the complete serialized typed `ReviewPacket`, including verified
  source metadata, two independent annotations, and a distinct final adjudicator;
- `m19_reference_map`: actual M1 EvidenceRef mappings for every M19 source,
  reviewer, and adjudicator evidence reference;
- `native_evidence_map`: actual M1 EvidenceRef mappings for every native
  evidence ID used by the queued relation pair;
- `m2`: the complete M2 annotated extraction record with source lineage,
  evidence references, adjudicated status, and byte-exact Gold spans.

The importer rejects unknown or duplicate queue items, tampered queue digests,
incomplete/non-adjudicated M19 packets, and invalid relation/evidence bindings.
It maps M19 accept/reject/conditional/abstain to positive/explicit-negative/
positive-with-conditions/unknown respectively. Reviewer identity is selected
deterministically from the two independent reviewers; the final adjudicator is
kept separate. Unknown remains auditable and is excluded from the training
objective.

The importer only serializes labels and admission bundles. It does not mint
M1 references, fabricate M2 spans, or certify Gold. The resulting admission
JSONL must still pass `classiang_native_admission.py` against the real M1
SQLite database, including byte-level M2 verification and train/dev isolation,
before any training command can consume it.

## 18. CPG-EI and existing yixiang asset integration boundary

This section records the reuse decision after auditing the existing `dev`
branch. It is specifically intended to prevent another parallel implementation
of capabilities already present in the repository.

### Existing assets to reuse

| Existing module | Existing capability | Native-core use |
|---|---|---|
| `prototype/cpg_ei_relation_operators.py` | Typed Boolean operators; ordered support for implication; explicit conditional context | Operator semantics and synthetic operator controls; do not reimplement its truth tables |
| `prototype/cpg_ei_generic_learner.py` | Dimension-generic Boolean monomial basis and trainable multi-output learner | Synthetic finite-state baseline and regression control only; it is a fixed feature-basis linear learner, not the native semantic core |
| `prototype/cpg_ei_mixed_operator_trainable_baseline.py` | Trainable mixed-operator polynomial baseline with train/dev/locked reporting | Matched synthetic baseline; do not promote its per-family supervised scores to transfer claims |
| `prototype/cpg_ei_compositional_ood.py` | Composed Boolean teacher benchmark and explicit claim boundary | Composition-OOD diagnostic; current protocol still adapts per family and is not zero-shot family transfer |
| `prototype/yixiang_role_transform.py` | Versioned argument permutations and transform composition | Reuse as the formal role-permutation primitive and reversal control |
| `prototype/yixiang_role_conditioned_transfer.py` | Joint role topology, ordered mechanism steps, context transforms, evidence-bound scoped transfer | Reuse as the structural constraint/evaluation contract for transfer |
| `prototype/yixiang_relation_invariants.py` | Role-typed edges, polarity, order, context and invariant checks | Reuse for relation-preservation and counterexample checks |
| `prototype/classiang_contrastive.py` | Evidence-grounded text-span encoder with explicitly reviewed hard negatives | Keep as the text observation encoder; it is not the relation-composition learner |
| `prototype/classiang_native.py` | Evidence-bound symbols, typed roles, conditions, contexts and bounded relation-set enumeration | Keep as the native graph/data substrate |
| `prototype/classiang_native_admission.py` | M19/M1/M2 Gold admission and byte verification | Sole native Gold admission gate; do not create another gate |

### Actual integration gap

The repository already has (a) typed finite relation semantics, (b) trainable
finite Boolean baselines, (c) role-permutation and role-conditioned transfer
contracts, (d) text-span contrastive learning, and (e) evidence-bound native
graphs. The missing component is not another taxonomy, queue, benchmark
catalogue, or embedding table. It is the trainable bridge that learns
compositional operators over the native graph while preserving the semantics
and evidence constraints of these existing assets.

The current `NativeRoleBindingModel` is not that bridge: it averages categorical
symbol embeddings and scores role bindings with a simple bilinear energy. It
does not learn a general relation operator, compose ordered relation sequences,
condition composition on typed context, propagate multi-hop state, or revise a
candidate structure from a counterexample. The current five-feature logistic
scorer is an even smaller baseline.

### Canonical architecture decision

Implement one native relational-composition core against the existing
`SymbolGraph` contract. Its stages are:

1. **Typed symbol state** — represent symbol type, typed attributes, domain,
   context and evidence lineage without treating source text tokens as the
   model's ontology.
2. **Role-conditioned relation operator** — each relation applies a learned
   operator to its named role-bound symbol states; argument permutations are
   explicit transforms, never inferred from identifier order.
3. **Explicit composition contract** — distinguish an unordered relation set
   from an ordered composition sequence. Canonically sorted relation IDs are
   only stable set identifiers and MUST NOT be interpreted as temporal,
   causal, or semantic order. An ordered sequence must be present in a
   versioned annotation/graph field and supported by the adjudicated claim.
   Legacy schema-v1 labels remain unordered; they must not be silently upgraded
   by sorting IDs or guessing from graph traversal.
4. **Context and scope operator** — condition relation application on typed
   context axes and adjudicated scope conditions; context mismatch is a
   defeater, not a low-confidence positive.
5. **Multi-hop composition** — compose intermediate role bindings while
   checking endpoint compatibility, polarity, order and source lineage at each
   hop. Reuse the existing role-transfer and invariant contracts for checks.
6. **Counterexample revision** — preserve the failed candidate and its
   counterexample, then update the responsible operator/constraint rather than
   only shifting a global pair score.
7. **Unknown/OOD head** — separate positive, explicit-negative and unknown;
   estimate calibration on a disjoint development set and abstain when evidence,
   vocabulary coverage, context or structural identifiability is insufficient.

The model must expose deterministic initialization, train, inference,
checkpoint save/load, operator inspection, and an auditable per-decision trace.
The trace must identify the applied operators, role bindings, ordered inputs,
context predicates, hop path, evidence IDs, counterexamples and abstention
reason. It must never convert a prediction into Gold.

### Integration sequence and acceptance

- Keep `classiang_native_review_queue.py`, the M19 importer, and the existing
  M1/M2 admission verifier as the only review-to-Gold path.
- M19 schema-v2 now carries explicitly adjudicated composition order and
  evidence references; the native importer maps those references to graph
  evidence and emits schema-v2 labels.
- Build the trainable operator core as a single implementation; adapt existing
  CPG-EI operators and yixiang role transforms through adapters rather than
  copying their semantics.
- Use CPG-EI finite Boolean datasets for deterministic operator/unit tests and
  matched baselines only. Synthetic success is not historical-text learning.
- Require role reversal, order permutation, context on/off, multi-hop path
  coherence, counterexample revision, unknown/OOD abstention, and provenance
  preservation tests before calling the core usable.
- Real model training remains blocked on licensed, source-verified, M19
  adjudicated historical-text Gold admitted through M1/M2. No current corpus
  candidate or unreviewed record satisfies this gate.

This is an integration boundary and implementation contract, not a claim that
the trainable native core or a foundation model has already been delivered.

## 19. First trainable native relational-composition operator core

Implementation added in:
- `prototype/classiang_native_operator_model.py`
- `tests/test_classiang_native_operator_model.py`

The model is a backend-neutral recurrent operator network over native typed
relations. It does not tokenize prose or use attention. The per-relation
representation is composed from relation type, named role slots, symbol type,
domain, typed attributes, relation conditions and context. A learned recurrent
composition operator consumes the adjudicated relation sequence; a three-way
softmax head predicts explicit-negative, positive, or unknown.

### Training contract

- Every example requires a typed `NativeGoldAdmissionReceipt` produced by the
  existing M19/M1/M2 admission path.
- Every order-sensitive example requires an explicit `OrderAdjudication`
  exported from M19 schema-v2, containing the exact relation sequence, order
  evidence IDs, reviewer, adjudicator and scope. The importer binds its order
  evidence through M1 and M2; the live admission verifier must pass before the
  training-example builder returns it.
- `fit` accepts train-split receipts only. `calibrate` accepts M2
  `validation` receipts only. Test and OOD splits are never used for fitting
  or threshold calibration.
- Relation IDs are never sorted to infer order. The exact sequence is retained
  in prediction traces.
- The model exposes deterministic initialization, SGD training, typed
  vocabulary coverage, confidence/coverage abstention, JSON checkpoint
  serialization and load.

### Current scope and limitations

This is the first executable trainable operator core, not a completed
foundation model. The initial implementation is a small recurrent network with
typed feature embeddings and a learned composition transition. It has not yet
demonstrated robust multi-hop reasoning, general counterexample-driven
operator revision, calibrated real-domain OOD rejection, or cross-domain
historical-text generalization. M19 now carries versioned `ordered_relation_ids` and
`order_evidence_refs` on the final adjudication (schema-v2). The native
importer verifies that the ordered IDs exactly match the queued relation set
and maps every order-evidence reference through both M19→M1 and native→M1 maps.
It exports schema-v2 labels with explicit native order-evidence IDs. The helper
`build_examples_from_verified_admission` obtains receipts by running the live
M1 SQLite/M2 byte-span verifier; it does not accept caller-created receipt
strings. M2 uses the split value `validation`, not a synthetic `development`
name. The low-level dataclass API remains available for unit fixtures, but
production training must use the verified-admission helper and preserve source
artifacts.

### Immediate validation gates

- Train/serialization round trip and evidence-gate rejection tests.
- Gradient/finite-value checks and deterministic replay.
- Role reversal and order permutation controls on matched graph structures.
- Context intervention and multi-hop composition tests.
- Counterexample revision and explicit unknown/OOD abstention tests.
- A real Gold training run only after order annotations are admitted through
  M19/M1/M2; current unreviewed corpus assets remain ineligible.

The existence of this module must not be reported as a trained historical
knowledge model. It is an initial native operator learner whose controlled
synthetic/fixture tests establish implementation behavior only.


## 20. Verified training CLI, unlabelled inference and counterexample revision

The shared label JSONL loader reads both schema-v1 unordered labels and
schema-v2 explicitly adjudicated relation sequences. Schema-v1 remains
unordered and cannot be silently upgraded.

The earlier two-split command is superseded by the process-isolated three-way
training interface in §22. Do not use a command that omits a locked-test
partition for final model acceptance.

For normal inference, callers use `NativeCompositionQuery` and
`predict_query`. This path takes only a graph, an explicit ordered relation
hypothesis and optional context; it does not require Gold labels or admission
receipts. Its result states `gold_status=not_gold`, retains evidence IDs and
reports an abstention reason. The supplied sequence is a query hypothesis, not
a claim that the source proves that order.

`revise_from_counterexample` accepts only explicit positive/negative Gold
examples with train-split M19/M1/M2 admission. It targets the recurrent
transition and relation/context projections at a caller-identified hop,
leaves unrelated relation embeddings and the output head fixed, and persists
the target relation, hop index, Gold label, evidence IDs, source lineage,
M2 verification digest and before/after probabilities in the checkpoint's
revision history. It cannot ingest model-generated labels as counterexamples.


## 22. Verified training CLI and process-isolated locked-test

The end-to-end runner is implemented in
`prototype/classiang_native_operator_model.py`. It requires train, validation
and locked-test labels plus their corresponding M19/M1/M2 admission bundles:

```bash
python -m prototype.classiang_native_operator_model \\
  --graph train-validation-graph.json \\
  --test-graph locked-test-graph.json \\
  --train-labels train-gold.jsonl \\
  --validation-labels validation-gold.jsonl \\
  --test-labels locked-test-gold.jsonl \\
  --train-admission train-admission.jsonl \\
  --validation-admission validation-admission.jsonl \\
  --test-admission locked-test-admission.jsonl \\
  --m1-database evidence.sqlite3 \\
  --checkpoint artifacts/classiang-native-operator.json \\
  --report artifacts/classiang-native-operator-report.json
```

Execution is process-isolated:

1. A short-lived preflight process reads all three partitions, verifies M19/M1/M2
   evidence, and checks case, lineage, M1-document, source-family and
   adjudication-group separation. It returns hashes and aggregate counts only.
2. The trainer process opens the train/validation graph plus train and
   validation labels/admissions only. The locked-test graph is a physically
   separate file and is never opened by the trainer. It initializes vocabulary
   from a train-only graph projection, fits train examples and calibrates on
   validation. An automated guard test fails if this process attempts to open
   the locked-test graph, labels or admission files.
3. The checkpoint is saved and SHA-256 sealed.
4. A separate read-only evaluator opens the locked-test graph, labels and
   admission only after sealing, verifies their hashes and the checkpoint
   hash before and after load,
   reruns M1/M2 verification, and reports final test metrics. It cannot update
   model parameters.

There is no synthetic-data fallback. Training stops when real admitted Gold
and byte-verifiable admission bundles do not exist. Current repository
candidate assets do not meet this condition, so this interface is implemented
but a real historical-text model has not been trained.

The authoritative admission gate also cross-checks schema-v2 relation
sequence and order evidence after import, preventing modified native labels
from changing M19 order while reusing the original M1/M2 admission bundle.


## 23. Role-binding representation and auditable inference trace

The per-relation representation now includes composite role-bound tokens
(`role-binding`, `role-attribute`, and `role-context`). This prevents the
previous bag-of-fields encoding from losing which attribute/context belonged
to which named argument. Inference returns a structured operator trace for
each relation and explicit adjacent composition links (source/target relation,
source/target role, shared symbol ID, evidence IDs). It also reports whether
every adjacent pair is structurally linked. This is a graph-connectivity
observation only: it does not claim causal direction or historical truth.


## 24. Native graph-link operator transition (checkpoint v2)

A further architecture audit found that the first recurrent core emitted
shared-symbol composition links in its explanation trace but did not feed those
links into the learned state transition. That would let a relation descriptor
sequence score without using the actual graph edge joining adjacent hops. The
core has therefore been upgraded to checkpoint/model v2 with a dedicated
`link_projection` matrix.

For each adjacent ordered relation pair, the transition encoder constructs a
directed feature vector from the shared symbol's source-role and target-role
embeddings, symbol type, domain, typed attributes and local context. A
connected/disconnected token distinguishes a verified structural link from
no shared-symbol link. The resulting vector is projected into the recurrent
state at that hop and receives its own back-propagated gradient. Counterexample
revision at a selected non-initial hop also updates that hop's incoming link
operator and retains the same M19/M1/M2 provenance record. The checkpoint schema
is bumped to v2; v1 checkpoints are rejected rather than silently loaded with a
zero-initialized missing operator.

Unlabelled query validation now permits structurally valid graphs containing
unreviewed candidate evidence. The prediction response explicitly reports
`evidence_reviewed`, lists unreviewed evidence IDs, keeps `gold_status=not_gold`,
and continues to apply vocabulary-coverage abstention. Training remains strict:
only fully reviewed graph evidence with live M19/M1/M2 admission can enter the
Gold training/validation path.
