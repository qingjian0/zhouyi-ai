# Zhouyi-AI 阶段 A–F 集成状态（2026-11-30）

## 结论

当前 `dev` 集成提交：`108c66071722b797470dfb88d12495568a1b9c9c`。

A–E 的关键工程资产已进入同一条可追溯链路；F 的真实古籍科学验收尚未完成。**正式 Gold-admitted works = 0，training-eligible works = 0。** 本轮没有把来源候选、合成实验或自动抽取内容冒充真实 Gold。

`main` 保持不变（`7c546bba200c6993d837019afc762111ab1ff837`）；本轮只集成到 `dev`。

## A–F 状态

| 阶段 | 已集成内容 | 当前验收边界 |
|---|---|---|
| A：证据与数据基础设施 | M1 原始文档/证据分块、M2 精确字节跨度、来源权利回执、M62 准入、M2 candidate-store RSS 基准 | 工程与字节完整性已验证；候选证据不等于语义 Gold |
| B：古籍来源与候选语料 | 95 个来源工作项、双许可 cohort、10,688 条来源文本候选、177 个规范书目身份 | 来源采集/复用完成；底本权利、逐字校勘和 M19 审阅仍未完成 |
| C：类象组合与非自回归认知 | 既有 CPG-EI 组合生成、原生关系槽/高阶组合、M58 非路径映射复用、既有研究评估矩阵 | 工程测试和合成实验通过；不能据此声称真实古籍泛化或因果有效 |
| D：动态上下文与反例修正 | M22 context revision 接入原生上下文；声明失效/重新验证状态；M1/M2 证据绑定；并行稀疏超边、递归组合与 M58 结构控制对照 | 代码和专项测试通过；真实领域干预样本与分组留出尚未完成 |
| E：原生基础模型与联合梯度 | UTF-8 byte 因果语言模型；可微 NativeStructureEncoder 镜像；语言/结构/对齐三重损失；双用途权利预检；M2→M1 精确跨度加载；联合 checkpoint | 联合梯度路径通过合成测试；尚无真实 Gold 训练、epoch 级完整训练/验证/locked-test 交付及 resume-safe optimizer checkpoint |
| F：真实数据与科学验收 | 已有评估框架、合成基准、M7/M50 等历史实验资产 | **未完成**：缺少 M19-adjudicated 真实 Gold、真实多源 holdout、多 seed、校准、消融及独立基线比较 |

## B 阶段来源资产

PR #640 已 squash 合并，提交：`f8aeb5e471e22087131060881fe5a9c52c90c2d6`。

- 30 个 Gujilab 结构化 JSON 文件，固定提交 `09a6873e46760f20027e20bf48814f5c5cc05d66`。
- 64 个 ECT-KRP 按篇 JSONL 文件，固定提交 `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`。
- 1 个从 Gujilab《周易》候选文本派生的《周易十翼》工作项，拆为十个独立候选层并保留父记录 ID。
- 177 个规范书目身份；《老子》/《道德经》统一为 `laozi`，`daodejing` 仅是别名，不是第二部作品或第二个 source family。

候选资产规模：

- 95 个来源工作项；13,168 条非空来源记录。
- M1：104 个完整文档、7,992 个证据分块。
- 可进入 provisional source-text seed 的记录：10,688 条，覆盖 78 个作品。
- CC0 声明 cohort：9,983 条、28 个作品；CC BY-SA 4.0 sidecar：705 条、50 个作品。两种许可物理分区，分别建立 train/dev/locked_test，并在各 cohort 内按 source family 隔离。
- 10,688 条 seed 记录均已逐条与 M1 SQLite 文档原始 UTF-8 字节跨度比对；7,992 个 chunk digest 已复核。

候选包：

- 文件：`classical-source-text-seed-candidates-m1.zip`
- 大小：63,974,944 bytes
- SHA-256：`1b64b2e429785bada577dc77e9c7a4681ba54845db6773d5078ea6219a4a3263`
- 采集/seed workflow：PR #640 对应 Actions run #4424 全部成功，包括 E01、E02-A/B、E02-D、E02-E/F、E02-G/H/I、E03-A 研究评估矩阵。

## A 阶段性能与完整性证据

PR #643 对应完整仓库 CI run #4436：

- unit-tests：2,901 passed，24 skipped（可选 PyTorch/tokenizers 依赖未在普通整仓 job 安装）。
- E12-A6 RSS benchmark：passed。
- M2 candidate-store benchmark：passed。
- 100,000 条 candidate-store 基准：peak RSS 约 38.3 MB；索引点查约 0.612 ms；首个 64 行页面约 16.8 ms；完整流式扫描约 22.1 s。

这些是 GitHub Linux fresh-process 合成基准，不是生产环境或手机设备性能保证。

原生 Classiang 专项 workflow #93 安装 PyTorch 后运行 90 项测试，全部通过，覆盖结构 logits parity、M2→M1 精确跨度加载、双用途/三 split rights preflight、联合梯度和 checkpoint、M22 上下文干预。

## 权利与文本层边界

- Gujilab 上游声明 CC0；该声明不替代具体底本/对象权利复核。
- ECT-KRP 声明 CC BY-SA 4.0；候选元数据保留署名与相同方式共享义务。
- Muyen 十翼 CC BY-NC-SA 4.0 版本仅保留为隔离备选，不进入默认采集/训练。
- Cinaclassics 仍是 rights-pending cross-check，不作为默认采集来源。
- 《道德经》通行本候选与马王堆帛书乙本保持独立；河上公、王弼注本作为独立文本层。
- 《周易十翼》十层拆分是候选整理，不是独立校勘，也不是 Gold。
- M67 扫描来源定位和页 9/10 复核信息已记录在 `docs/YIXIANG_M67_SCAN_BACKED_SOURCE_AUDIT_V0_1.md` 与 issue #630；项目级独立转录、双人复核和 M19 仲裁尚未完成。
- issue #637 的《老子》/《道德经》规范身份修正已随 PR #640 合并；版本级校勘、独立审阅和 Gold 准入仍未完成。

## D/E 集成

PR #643 已 squash 合并，提交：`108c66071722b797470dfb88d12495568a1b9c9c`。

D 阶段：
- M22 声明前后状态、维度、假设、review status 与 stale/revalidated 状态进入原生上下文。
- 证据 ID 不作为模型 token；来源追溯留在 M1/M2。
- context intervention 必须绑定同一 M22 revision，并检查触发 EvidenceRef 的 M1/M2 admission 覆盖。
- M58 被标注为 context-agnostic structural control，不伪称它具有上下文输入能力。

E 阶段：
- 复用现有 UTF-8 byte LM 和 NativeStructureEncoder，不引入 Transformer 或第二套 Gold store。
- TorchNativeStructureEncoder 从既有 token/relation/role/position/slot/output 参数初始化，并保留 role-bound、all-pairs、n-way 特征契约。
- 联合 objective = byte causal LM loss + structural composition loss + text/structure alignment loss。
- 同一个 optimizer 必须覆盖两条分支全部参数，并验证两侧非零梯度。
- M2 span 必须重新绑定 admission receipt，解析到 M1 不可变字节并校验 offset/SHA-256；language/structure 两种 training rights 用途均需对 train/validation/locked-test 三个 split 通过。
- 联合 checkpoint 保存模型参数与 preflight/provenance 摘要。

## F 阶段真正阻塞

当前真实 Gold 数量为 0，训练资格数量为 0。不能用以下内容替代：

- 上游文本候选或自动拆分；
- OCR/转录文本与扫描件的简单一致；
- 合成训练、合成负例或研究 smoke test；
- CI 通过或模型参数更新。

要完成 F，必须先有可审计的版本/底本与对象级训练权利、精确页/叶和字节定位、真实 M19 关系/类象标注、独立审阅与仲裁，再进行 source-family/object-family/context-family 隔离的 train/dev/locked-test。其后才有资格报告多 seed、校准、消融、失败案例，以及相对 M58/递归/静态上下文/无先验模型的真实对照结果。

**当前最重要的事实：工程链路已明显推进，但真实 Gold 和科学泛化尚未验收。**
