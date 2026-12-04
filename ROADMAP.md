# 2026-12-04 CPG-EI 项目方向校准（优先于下方历史状态快照）

## 项目总目标重新确认

Zhouyi-AI 的主项目是 **CPG-EI：组合并行生成与易象启发式认知架构**。Classiang 类象认知是关键能力和原生模型实现路线，不是项目总目标；CPG-EI 不应被降级为可替换的类象计算后端。易象状态、算子和结构先验属于核心研究机制，但必须可学习、可消融和可证伪。

## A–F 实际状态核验（2026-12-04）

| 阶段 | 已有证据 | 尚未完成 |
|---|---|---|
| A 架构收敛 | 本 PR 正在统一 README、研究总纲、架构入口和 Classiang 子系统边界 | 全量分支/PR/代码资产复用矩阵、统一运行契约与最终集成仍待完成 |
| B 核心闭环 | CPG-EI、易象、Classiang、证据与生命周期均有独立原型/接口 | 尚未证明它们已组成一个 clean-checkout 可运行的完整 CPG-EI 闭环 |
| C 原生模型 | CPG-EI 合成研究模型已训练、封存、重载并完成样例推理；原生 Classiang 有语言/结构联合训练入口 | CPG-EI 模型仅覆盖有限合成布尔关系；原生 Classiang 尚无真实 Gold 训练 checkpoint，联合模型仍需真实数据和统一架构接入 |
| D 真实数据 | 首批经典文本已有 M1/M19 候选与审核基础，文本优先路线已确立 | 当前正式 Gold-admitted works 与 training-eligible works 仍为 0；16 部目标尚未全部成为可训练 Gold |
| E 能力验证 | 多项 CPG-EI 合成机制、OOD、识别性、计算量和优化器对照已有可复现报告 | 易象真实语义贡献、自然语言能力、统一模型跨域迁移、并行实际加速和自组织学习尚未验证 |
| F 交付部署 | 有可复现的合成 CPG-EI 模型工件与报告 | 尚无完成真实古籍训练、通用自然语言能力和目标设备验收的 CPG-EI 成品 |

## A–F 收敛路线

| 阶段 | 当前目标 | 交付标准 |
|---|---|---|
| A 架构收敛 | 统一 CPG-EI 总体定义、模块边界、数据契约和唯一主线；盘点已有分支/PR/代码，去重而不重做 | 一份权威架构、资产复用矩阵、可追溯状态清单 |
| B 核心闭环 | 将易象状态、语义结构、稀疏高阶组合、并行候选、全局协调、证据校验接成可运行闭环 | clean-checkout 可运行端到端样例，覆盖成功、冲突、拒绝和预算耗尽 |
| C 原生模型 | 复用原生结构、并行超边、语言和联合训练实现，统一训练/推理接口与梯度路径 | 可复现训练、checkpoint、独立评估；明确外部 LLM 贡献 |
| D 真实数据 | 按文本优先推进首批经典 16 部（必须含《道德经》）及必要多域任务数据；复用已有 M1/M2/M19 队列和审核结果 | 来源/版本/许可可追溯、AI 内容审核可用、训练用途合规、可用 Gold 分层 |
| E 能力验证 | 验证易象先验、高阶组合、并行推演、自组织学习、类象迁移的独立贡献 | 匹配预算强基线、消融、多种子、OOD、失败案例和资源报告 |
| F 交付与部署 | 形成可演示、可训练、可评估的 CPG-EI 模型和运行系统 | 版本化模型、训练/推理入口、评估报告、设备性能和复现说明 |

## 当前已知状态（基于本轮仓库核验）

- CPG-EI 合成研究模型已在 2026-12-02 训练并交付：Actions run 46898621582，artifact 15614481752；包含多项式基线与符号支持约束混合模型，已完成权重封存、重载和样例推理。该模型只在有限合成布尔关系任务上训练，不是古籍训练模型、中文语言模型或通用基础模型。锁定集混合模型 bit accuracy 约 90.23%、exact-state accuracy 约 39.70%；符号穷举基线不属于神经模型。
- 2026-12-02 的 14 项 CPG-EI 基准审计显示：部分有限语法和合成任务有可复现结果，同时存在组合 OOD、可识别性和预算效率边界；不能把这些结果外推为真实易象认知。

- dev 已有 classiang_native_foundation.py、classiang_native_parallel.py、classiang_native_language.py、classiang_native_joint.py 等原生模型组件；另有 cpg_ei_mvp.py、易象 M56 等研究原型。它们是重要复用资产，但文件存在不等于整体 CPG-EI 已集成。
- 原生语言/结构联合训练入口已经存在，但真实 Gold-admitted works 与 training-eligible works 在现有项目状态记录中均为 0；不能宣称真实古籍训练已完成。
- Omega/Transformer 混合模型保留为消融基线，不作为最终模型定义。
- 当前 README、研究总纲和架构文档曾将类象认知设为项目第一目标，并将 CPG-EI 降为可替换后端；该定位与本次确认的 CPG-EI 项目目标不一致，须以本文件和修订后的总纲为准。
- 旧分支、旧 PR、实验报告和审核流程均先做代码级核验与复用评估；不批量合并、不因分支数量而删除、不为重复文档再造一套计划。

## 执行原则

1. 先复用 dev 已有实现，避免重复造轮子；以代码、测试、exact-head CI 和训练产物判断完成度。
2. 合成实验只证明有限机制，不替代真实语义、真实文本和跨域能力验证。
3. Gold 质量要求保持必要的来源、版本、许可和训练用途边界；流程不应无限扩张，AI 可承担内容审核和初筛。
4. 先建立一个端到端 CPG-EI 最小闭环，再按实际瓶颈扩展，不继续堆孤立实验。
5. 研发集成仍以 dev 为目标；main 保持稳定。此方向校准以 Draft PR 提交，不自动合并。


# 2026-12-01 最新集成与验收状态（优先于下方历史快照）

- **PR #660 已 squash 合并到 `dev`**：合并提交 `0c334edc9cce40997400a873cde96b5c39921101`，源分支精确头 `66079d35d8247b3625ad5852c6053e25073f899c`。该合并集成 AI 辅助古籍内容审查、M19 AI invocation/provenance 校验、文件型 Gold manifest schema v5、native M19/M1/M2 packet digest 绑定，以及来源权利尽调资料；没有修改 `main`。
- **PR #661 已 squash 合并到 `dev`**：合并提交 `78b82365896a554be112fa82dc9a2a5fdad6ea8f`，源分支精确头 `c796f8c94e335efe1c8b937d06f17dce341dd320`。新增有界 M19 AI 调用执行器：初审 A/B 必须使用不同的 provider/model 身份；第三次调用执行裁决；每次调用保留模型返回的 invocation ID、provider/model、时间戳和 prompt/input/output 摘要；调用前检查源文本 SHA、UTF-8 长度、M1 byte span 与连续 chunk 覆盖；限制证据引用到逐条 M1 allowlist；要求显式 `--limit`，CC0 与 CC BY-SA 4.0 cohort 分开执行。该实现只完成真实调用路径代码集成，不表示已经配置 provider 或审核任何古籍。
- **PR #661 exact-head CI #46624684166：success**。单元测试 **2,978 passed / 30 skipped**；M2 candidate-store RSS、E12-A6 RSS、Research Detection 均 success；research-evaluations 按本次路径条件 skipped。具体 CI：https://github.com/qingjian0/zhouyi-ai/actions/runs/46624684166。
- **M19 执行限制必须保留**：PR #662 已增加单次调用级追加检查点和输出文件排他锁。每条成功且通过角色结构验证的模型调用先写入 `<output>.invocations.jsonl` 并 fsync，恢复时按队列 manifest/task、角色、prompt/input digest 和 provider/model 配置核验后复用；`<output>.lock` 防止并发写入。它不是 exactly-once 计费：请求已经由提供方完成但响应丢失，或响应收到后检查点落盘前进程退出时，结果仍可能不确定并发生重调。日志损坏、配置变化、任务变化和 stale lock 均 fail closed；不得自动破坏锁或重试未知调用。provider 凭证只在外部运行环境配置，初审模型为 `M19_AI_REVIEWER_A_MODEL`、`M19_AI_REVIEWER_B_MODEL`，裁决模型为 `M19_AI_ADJUDICATOR_MODEL`，API Key 可用共享或角色专属环境变量；不得把密钥提交到 Git 或聊天。

- **精确 PR-head CI #46619094592：success**。单元测试 2,965 passed / 30 skipped；E12-A6 RSS、M2 candidate-store RSS、Research detection 与 6 个研究评估组全部 success。原生语言专项 #46619094683 success；古籍候选采集 #46619094535 success。
- **精确 PR-head M2 合成基准（Linux，100,000 records）**：peak RSS 38,100,992 bytes，索引点查 0.595 ms，64-row 首屏 14.744 ms，100k keyset scan 18.444 s。E12-A6 1k/10k/50k fixtures 峰值 RSS 分别约 28.88/28.93/28.92 MB。均为 CI 主机合成观测，不是手机端或生产环境保证。
- **合并后 dev push 验证**：run [#46620404747](https://github.com/qingjian0/zhouyi-ai/actions/runs/46620404747)（commit `0c334ed`）已于 2026-12-01 09:55:12Z 完成并 **success**：unit-tests 2,965 passed/30 skipped、E12-A6 RSS、M2 RSS、Research detection 和 6/6 research-evaluations 全部 success。原生语言专项 [#46620404801](https://github.com/qingjian0/zhouyi-ai/actions/runs/46620404801) success。该次 post-merge run 验证合并代码 `0c334ed`；之后的 `dafd139` / `e906f327` 均为仅文档变更。
- **CI 纠错根因**：先修复 v4 fixture 缩进、AI reviewer ID 与双 reviewer 列表不一致、M19 abstention 结果摘要和 packet digest 未同步；随后修复 tiered v4 / AI v5 manifest fixture 在变更 rights receipt SHA 后未将完整 manifest 写回磁盘的问题。以上均为测试夹具修复，没有降低生产验证器、AI invocation provenance、M1/M2 字节证据或 Gold 准入标准。
- **PR #659** 已合并到 `dev`（`d0307ca28b2bacab7d59d72ffb205f1ba0f513a5`）；**PR #658** 按 text-first 决策关闭、未合并，不再推进图像/JPEG/OCR采集。#660 的 merge commit 之后，`dev` 文档补充提交为 `dafd139ea3f6cffb1f5115e8fdc21ae56f2a89a6`（《老子》传承线索说明）。
- **现有 16 部 M19 队列保持原样**：756 条，CC0 535 条、CC BY-SA 4.0 221 条；756 条 M1 字节证据完整，但均为 `source_unverified`，双 AI 初审 0、AI 裁决 0、M2 Gold spans 0。旧语料 43 条 / 52 claims 只有 16 条唯一匹配的未审阅建议；12 条未匹配、1 条歧义、16 条队列外记录，不自动生成 M19 标注。
- **《周易》文本警告继续保留**：经文候选 69 条存在版本/页码见证缺口、十翼混层，以及 #2 合并卦、#68 重复卦风险；十翼另有 10 条独立记录。不得自动拆卦、去重或把十翼归入经文 Gold。
- **《老子》保持单一规范作品 ID `laozi`**：传世本 81 条候选已复用现有 M1/M19，仍未通过底本认证。河上公、王弼、帛书甲乙、郭店各保留不同 edition/witness/textual-layer；新增《老子》审计说明王弼/河上公传世文本存在共享的大传承线索，需在 source-family split 中防泄漏，但不能据此合并文本或注释。
- **最新 Classiang 研究产物审计（PR #661 exact-head CI #46624684166）**：四尺度文本 NB 监督基线在短句/长句/长文/超长上下文的合成分组隔离验证指标均为 1.0，但短句与长句验证各只有 1 条记录，长文/超长上下文仍为 chunk-level 指标，最大 chunk 约 195 字符，`cross_chunk_memory=false`；超长样本总长约 49,480 字符不代表模型一次性处理了超长上下文。对比式稀疏线性基线仅 10 条训练、2 条验证、12 条显式审阅负例，验证 1.0 不能证明语义泛化。CPU NumPy 稀疏关系查询在受控 Linux 合成图上较 Python 路径快约 1.18–2.53 倍，仅为微基准。以上都属于合成/受控工程基线，不是类象真实语义准确率、跨域迁移能力或端到端生成能力证明；后续必须以独立审阅真实多域 Gold、source-family-held-out、组合 OOD、跨块依赖和强基线对照验收。
- **756 条队列来源/权利谱系复核（2026-12-01）**：队列顶层 `edition_id` 与 `witness_id` 均为 null（756/756）；M19 source 层 `edition_id` 是 `pending-edition:...` 占位值，`witness_id` 是本地 upstream cache 文件路径，不是可验证的印本/抄本身份；`source_status=unverified_transcription` 仍为 756/756。535 条 Gujilab 汇编候选的 pinned README/LICENSE/CITATION.cff 声明 output 数据 CC0，但 README 显示来源混合殆知阁、chinese-poetry、ctext.org、Wikisource 等；殆知阁仓库根目录未见 LICENSE，且 README/使用须知未给出具体版本/见证；chinese-poetry 有项目级 MIT，但没有为队列记录给出对应版本见证。221 条 ECT-KRP 候选的 CC BY-SA 4.0 仍仅是聚合物声明的许可 cohort，不代替上游文本权利链与见证身份核验。继续保留当前许可分组作为流程标签，但不将其视为单条文本的完整 rights receipt；没有任何来源状态或 Gold 状态升级。详细 pinned evidence 见 [issue #637](https://github.com/qingjian0/zhouyi-ai/issues/637#issuecomment-7308521998)。
- **M19 自动执行器（PR #661、#662，均已合并）**：#661 提供双盲审、AI 裁决、M1 证据 allowlist 和队列级校验；#662 增加逐调用 fsync 检查点和并发输出锁。PR #662 精确头 CI #46627208426：**2,981 passed / 30 skipped**，M2 RSS、E12-A6 RSS、Research Detection success，research-evaluations 按条件 skipped。真实 provider 仍未配置；756 条真实 AI 初审 0、裁决 0。检查点降低了已持久化成功调用的重复计费风险，但不能消除响应丢失等不确定窗口，不能宣称 exactly-once。
- **准入状态不变**：正式 Gold-admitted works = 0；training-eligible works = 0。AI 内容审查不构成印本/抄本认证，也不产生法律权利授权；现有来源权利收据门禁继续独立执行。
- **稳定分支**：`main` 仍为 `7c546bba200c6993d837019afc762111ab1ff837`，未修改。

---

# 2026-12-01 执行增量（优先于下方 2026-11-30 快照）

- **PR #659 已合并到 dev**：squash commit `d0307ca28b2bacab7d59d72ffb205f1ba0f513a5`。规范见证目录现已明确 TLS KR5c0057 是 A/B/C 复合数字层；component B 河上公本扫描、马王堆 A/B 分开登记；ECT-KRP/KR5 81/81 与 ECT-KRP/TLS 80/81 的比较口径已分开。新见证仍是候选，不增加 Gold。
- **PR #658 已按文本优先决定关闭（未合并）**：停止额外图像下载/JPEG 采集与图像工作流；保留已登记的页级来源 URI 和文本/见证元数据，不将图像作为模型输入。
- **PR #660 AI 审核与权利尽调**：141 条候选引文的字符区间和 UTF-8 字节区间均逐条精确核验；15 条《老子》二次 AI 评议已绑定固定源文本，45 条候选关联既有 16 部 M19 队列、96 条明确标记为队列外。AI 内容审阅不能替代来源见证认证、第三方权利授权或法律意见；既有权利收据流程仍独立保留。
- **本轮 CI 纠错**：对最新失败日志定位并修复 4 个测试夹具问题：v4 测试 fixture 缩进；M19 abstain 测试在改动结构化裁决结果后重算 output digest；两个 native AI-reviewed label fixture 将 reviewer_id 与双 reviewer 列表对齐。并把 dev 最新的 #659 五文件改动整合进 PR 分支，形成双父合并提交 `9dd160b5fe791320eb62c43b52c0045cec24c109`。
- **当前验收边界**：以上修复尚待最新精确提交的完整 CI 复验；旧提交的 CI 失败与通过均不替代新提交结果。正式 Gold-admitted works 仍为 0，training-eligible works 仍为 0；756 条既有 M19 包仍不能被描述为已完成来源核验/Gold。
- **分支策略**：研发只落在 `dev` 的 PR 分支；`main` 不动。AI 内容审阅可按既定 G1/G2/G3 invocation 结构执行；来源权利授权仍按现有独立人类授权/收据流程，不伪造签名或授权。

---

# Zhouyi-AI 开发路线图（2026-11-30 更新）

> 本路线图以 `dev` 当前集成状态为准；`main` 是稳定分支，未经明确发布决策不修改。状态只表示代码/实验资产的实际落地程度，不把设计文档、工具存在或历史 CI 结果等同于验收通过。

## 最新集成与验收状态（2026-11-30）

- **最新集成（2026-11-30）：** PR [#640](https://github.com/qingjian0/zhouyi-ai/pull/640)、[#643](https://github.com/qingjian0/zhouyi-ai/pull/643)、[#644](https://github.com/qingjian0/zhouyi-ai/pull/644) 与 [#646](https://github.com/qingjian0/zhouyi-ai/pull/646) 均已 squash 合并至 `dev`。合并提交分别为 `f8aeb5e471e22087131060881fe5a9c52c90c2d6`、`108c66071722b797470dfb88d12495568a1b9c9c`、`656e17196e6b63b3b3a7c2382730a3458e22f53b`、`9559f636f529606b533145f4c7af7e6ef57af979`。#640 批量接入 95 个来源工作项、13,168 条非空 M1 来源记录、104 文档/7,992 chunks，并形成 10,688 条/78 作品双许可候选 seed；#643 接通 M22 动态上下文与原生语言/结构联合梯度；#644 接通 canonical M19/M1/M2 admission 到联合训练、validation 选模、locked-test 单次评估和 model/optimizer checkpoint 恢复；#646 将既有 43 条候选来源/52 条未审阅类象主张与 16 本/756 条 M19 队列做唯一匹配，产生 16 条精确 M1 字节跨度的未审阅建议，并把《周易》合并卦、重复卦和十翼层风险写入审阅任务。#646 精确头完整仓库 CI #4459：2,915 passed/27 skipped，E12-A6 与 M2 100k RSS 均通过；采集 workflow #86 通过。M2 100k 合成 benchmark：peak RSS 38,174,720 bytes、point lookup 0.785 ms、64-row first page 22.9 ms、full scan 30.51 s。采集/M1 字节完整性和 claim quote spans 已独立校验；所有 756 M19 项仍为 `source_unverified`，16 条旧 claim reuse 均未审阅。合并后 `dev` push CI #4460 已通过：2,915 tests passed/27 skipped，E12-A6 与 M2 100k RSS 均 success。该次 M2 基准 peak RSS 38,076,416 bytes、索引点查 0.844 ms、64-row first page 29.3 ms、full scan 40.03 s；这是 Linux 合成 benchmark，不是手机/生产环境保证。A–F 精确状态、权利边界与阻塞见 [A–F 状态报告](docs/PROJECT_STAGE_A_F_STATUS_2026-11-30.md)。正式 Gold-admitted works = 0、training-eligible works = 0；`main` 仍保持 `7c546bba200c6993d837019afc762111ab1ff837`，未修改。
- **M67 页面任务登记（PR #647，已合并）：** 合并提交 `d6b61ebf1be22d066230aa03c7dc40ecab135f55` 新增 `data/m67/zhouyi_sibu_congkan_page_tasks_v1.json`，将四部丛刊 DJVU 第 9、10 数字页登记为 4 个独立待转录任务（传世经文候选层/王弼注文分别处理）。它只保存 scan/witness 来源链和页级 URI；转录文本、M1/M2 spans、两名 reviewer、独立裁决与 transcription rights 均留空，所有任务非 Gold、非训练。没有复制 Wikisource CC BY-SA 转录，也没有将扫描图像作为模型输入。PR [#647](https://github.com/qingjian0/zhouyi-ai/pull/647) exact-head CI #4461 / run #46333069556 的所有必需 jobs 成功；合并后 dev push CI run #46338284986（workflow #4465）已完成，10 个单测、性能与研究评估 jobs 全部 success。合并任务登记不等于 M67 人工转录完成。
- **《老子》传世本候选审计（2026-12-01 追加核验）：** ECT-KRP 固定文件 `KR5c0057.jsonl` 仍为 81 条连续章节候选记录；README 说明该仓库对原文作过去除注释/旁文、标点、空白和非汉字字符的计算处理，因此它不是外交式逐字转录。Kanripo 官方目录 `KR/KR5c.txt` 将 `KR5c0057` 标为“《道藏》王弼《注》本《老子》正文”，`BASEEDITION=ZHW`；该字段的精确印本展开仍未核定。Kanripo 的 `master` 与 `tls` 分支目前同指 commit `8f585085ff4ef2580eeb0f4376a763a62bcc7a95`（提交说明仅为“New branch tls”），不能把 `tls` 标签视作独立底本或独立见证。Christian Wittern 关于 Kanseki branch 的说明区分大写 recension branch 与小写 interpretation branch，可作为解释技术分支名称的背景，但不替代本书的物理见证认证。ECT-KRP 固定仓库声明 CC BY-SA 4.0，且 README 将其文本整体列为该许可；因此继续保留队列 CC BY-SA 候选分组，但具体来源权利、授权链、署名与 ShareAlike 义务仍需绑定到实际使用对象与用途收据。81 条仍全部 `source_unverified`，独立标注/仲裁为 0。追加证据与限制已记入 [issue #637](https://github.com/qingjian0/zhouyi-ai/issues/637)。
- **前一轮集成（2026-11-29）：** PR [#636](https://github.com/qingjian0/zhouyi-ai/pull/636) 已 squash 合并至 `dev`，合并提交 `6db6917c1d0033c57afa37a7c3c3c4745e9f2c74`；重复 PR #635 已关闭，issue #634 已关闭。PR #636 将独立文本 Gold manifest 与 native graph+labels CLI 的训练准入统一到来源对象、不可变文本摘要、逐字节跨度、用途、split scope、来源家族隔离和双人审阅/仲裁回执；legacy boolean-only manifest 被拒绝，synthetic fixture 明确标记非历史 Gold。合并后 push 工作流 [#46267504276](https://github.com/qingjian0/zhouyi-ai/actions/runs/46267504276) 已完成：unit-tests **2,874 passed/20 skipped**（375.121 秒），E12-A6 RSS、M2 candidate-store RSS、research detection 全部 success；research-evaluations 按路径条件 skipped。20 项跳过包括可选依赖未安装的原生语言/Tokenizer 测试，因此不宣称这些可选路径已在该 CI 环境实测。合成 RSS/吞吐基准不构成真实 Gold 或模型能力证据。PR-head CI [#46266967291](https://github.com/qingjian0/zhouyi-ai/actions/runs/46266967291) 同样全部必需检查成功。比较 `main...dev` 显示 main 仍为 `7c546bba200c6993d837019afc762111ab1ff837`，未被本轮修改；dev 与 main 保持分离。
- **古籍见证目录增补：** `data/classical_yixiang_source_catalog.json` 已新增两个独立的周易前清见证候选：国家图书馆藏明赵府味经堂刊本 NCL-00007（十卷、四册、191 页数字扫描），以及日本国立国会图书馆庆长十年（1605）伏见版古活字本 NDL 2543692/2543693（六卷，数字分部 [1]/[2]，81/85 页）。它们作为 `zhouyi_jing.additional_witness_candidates` 登记，不增加作品数（仍为 149），不提升现有《四部丛刊》记录状态，不导入转录文本；两个候选均为 `training_eligible=false`、`gold_admission=false`，精确页/叶定位、经文与注释层拆分、转录权利和训练用途仍待核验。已记录 NDL Next Digital Library OCR 的 JSON/ZIP API 作为候选文本提取路线，但这两个 PID 的 API 可用性尚未实测；NDL 明确说明 OCR 与自动阅读顺序可能出错，因此 OCR 只能作候选转录，不能直接进入 Gold。Commons/NDL 的 PDM/PD-scan 元数据也不替代逐对象权利审查。

- PR #622 的功能集成提交为 `59f8013c6b4ab7ed56e54c1fe6fbb699a8c1b8b1`（2026-11-29）。PR #617（Gold 准入）、#606（E09 原子快照发布）、#620（原生有序关系组合原型）、#621（原生算子 CPG-EI 互操作）和 #622（原生非路径映射复用 M58）均已合并到 `dev`；其后仅有 README/路线图状态同步提交。`main` 未修改，当前 HEAD 仍为 `c4cc2e7836aa46e61c9bde7bf29d5fe6607677d5`。
- PR #624 已于 2026-11-29 合并到 `dev`，合并提交 `53392b0e90131edf8aa7cca5e6b9fc60604f514b`。合并前精确头 `559282ca7a149d56ded1d1cc82e71099e8acef51` 的 Actions [#46230939550](https://github.com/qingjian0/zhouyi-ai/actions/runs/46230939550) 中 unit-tests、E12-A6 RSS、M2 RSS、research detection 全部成功；research-evaluations 按路径条件跳过。Stage C 已新增独立关系槽的非自回归稀疏高阶组合头、NumPy CPU 向量化执行和既有 Gold trainer 接入；Stage D 已新增易象/动态状态上下文适配、证据约束反例修正及 held-out context-intervention sensitivity evaluator。以上是工程实现与 CI 证据，不代表真实古籍训练或语义泛化。真实 Gold、compute-matched M58/递归对照、易象先验消融、组合 OOD、目标设备基准及科学验收仍未完成。
- PR #632 已于 2026-11-29 squash 合并到 `dev`，提交 `9192dc648a9b3352f7d4048902862b18fffeb558`：M1/M2-backed 原生语言、结构和 legacy role-binding 三条训练路径统一要求用途明确的来源权利回执；回执覆盖 M2 record 的完整 EvidenceRef 读取集合，并将实际解析的 rights/admission 字节摘要绑定到预检、训练及 locked-test。合并后 dev push [#46258713574](https://github.com/qingjian0/zhouyi-ai/actions/runs/46258713574) 的必需检查全部成功：2,851 项 unit-tests（388.03 秒）、M2 RSS、E12-A6 RSS、research detection；研究评估按路径条件跳过。原生专项 [#46258713624](https://github.com/qingjian0/zhouyi-ai/actions/runs/46258713624) 成功。M2 1k/10k/50k/100k candidate store 峰值 RSS 为 33.24/35.77/38.19/38.23 MB，100k 点查约 0.845 ms、64 条首屏约 28.9 ms、keyset 流扫描 100k 条约 40.25 秒；E12-A6 1k/10k/50k records（3k/30k/150k events）峰值 RSS 约 28.91/29.09/29.04 MB，150k events 恢复约 7.13 秒。均为 GitHub Linux fresh-process 合成观测，不是生产或目标设备保证。该实现只关闭 M1/M2-backed 原生训练，不代表人审声明获得密码学身份认证。独立 manifest-v2 文本 Gold 与 graph+labels CLI 的后续权利门禁见 [issue #634](https://github.com/qingjian0/zhouyi-ai/issues/634)。
- PR #627 已于 2026-11-29 squash 合并到 `dev`，提交 `0cbc73fbaf56e911d6f9b3ae03f1d547646410cb`；合并前精确头 `da1d7c4d55c60666de37a1a4a427c560c1386e41` 的原生语言专项 CI [#46248124904](https://github.com/qingjian0/zhouyi-ai/actions/runs/46248124904) 和整仓 CI [#46248124877](https://github.com/qingjian0/zhouyi-ai/actions/runs/46248124877) 全部成功，包括单测、M2 RSS、E12-A6 RSS 及 E01/E02/E03 研究评估矩阵。新增原生结构编码器、UTF-8 byte 因果语言分支、M19/M2/M1 精确跨度 Gold-gated 语言训练入口和独立 locked-test 评估。该合并是 E 阶段工程基线，不是完整模型验收；真实 Gold 仍为 0，结构端手工梯度与语言端 PyTorch 尚无端到端联合梯度。
- PR #629/#631 已建立文本优先古籍契约和上游复用：15 部候选作品中，7 部 Gujilab 候选已暂存 M1，共 524 份文档、657 个证据块、1,699,629 UTF-8 字节；7 部 Cinaclassics 许可待核验隔离，十翼来源因 CC BY-NC-SA 4.0 隔离。来源目录 149 个唯一条目。候选暂存不是 Gold，当前 Gold-admissible works = 0；仍需底本/版本确认、逐页转录核验、版权与训练权利确认、双人独立标注和仲裁。周易候选原始 JSON 已审计：69 条记录中 `zhouyi#2` 合并坤/屯、`zhouyi#68` 重复屯；五篇十翼独立、五篇内嵌，且缺少版本/见证本/页码字段。审计快照 `data/zhouyi_upstream_source_quality_audit_v1.json` 与 [修复边界](docs/ZHOUYI_UPSTREAM_SOURCE_AUDIT_V1.md) 已入库；禁止自动去重或无证据拆分后升格 Gold。
- PR #620 的原生类象算子已经进入 dev：typed symbol/relation graph、显式有序关系组合、train-only 初始化、validation-only 校准、M19/M1/M2 证据绑定、进程隔离的 locked-test、manifest v2 和图 role metadata 均已集成。PR #621 将原生算子输出接入共享 CPG-EI DTO，模型版本绑定完整参数快照摘要，保留 ordered relation hypotheses、evidence refs、abstention、unknown/inconsistent 区分与 evidence reveal。PR #622 复用 M58 实现原生 SymbolGraph 的有序二元/高阶非路径映射、预算约束与证据保真，不创建第二套搜索引擎/候选注册表。
- 精确提交 `3c57cb48f84071b7072b3f00ea568e46420a2bc8` 的整仓工作流 [#46206401098](https://github.com/qingjian0/zhouyi-ai/actions/runs/46206401098) 全部必需检查通过：2,739 项单元测试（366.830 秒）、E12-A6 RSS、M2 candidate-store 1k/10k/50k/100k RSS。PR #622 精确头 `4cb643129e2ce1fdad7e439fc09e09c58602ba75` 的 [#46209435479](https://github.com/qingjian0/zhouyi-ai/actions/runs/46209435479) 单测、E12-A6 RSS、M2 RSS 与 research detection 均通过；research-evaluations 按路径条件跳过。合并提交 `59f8013c6b4ab7ed56e54c1fe6fbb699a8c1b8b1` 的整仓集成工作流 [#46213539690](https://github.com/qingjian0/zhouyi-ai/actions/runs/46213539690) 已完成，unit-tests、E12-A6 RSS、M2 RSS、research detection 均成功，research-evaluations 按路径条件跳过。
- PR #618（Omega）保留为研究消融基线。其确切头 `9712863defc206430bc54dbf2ed670102015053f` 的工作流 #46087519402 通过工程测试，但模型仍是 Transformer 注意力 + GRU + 潜在类象槽、字符级 tokenizer 和微型合成冒烟训练；这不是最终基础模型，也没有证明真实类象语义能力。
- Gold 数据状态仍是最大阻塞：来源目录现有 149 个唯一条目；PR #631 的首批 15 部上游候选中，7 部 Gujilab 文本已进入 M1（524 文档、657 证据块、1,699,629 UTF-8 字节），7 部 Cinaclassics 因许可待核验隔离，十翼因 CC BY-NC-SA 4.0 隔离。正式 Gold-admissible works 仍为 0。此前 43 条语料记录仍是 candidate，52 条 claims 未审阅，26 个案例未审阅；52 条 claims 的 supports 均为空、46 条 counterevidence 为空，旧记录仍缺可核验页码/叶码定位和逐项 license_verified/training_use_allowed。候选 M1 暂存不等于可训练 Gold，仍须确认版本/底本、文字层次、转录准确性、权利和双人独立标注/仲裁。
- 历史定位记录（2026-11-19，已被 2026-12-04 CPG-EI 方向校准取代）：当时将领域无关类象认知置于项目第一位；现改以 CPG-EI 为整体架构目标，类象认知作为关键能力和原生模型实现路线。此前 CPG-EI 合成算子、组合 OOD、角色变换、关系不变量和 M7/M50 资产继续作为核心机制证据与对照，不外推为真实能力。
- 当前原生核心是可审计的有序关系组合工程原型，不是完整非自回归 CPG-EI 生成器，也不是已训练的通用语言基础模型。真实 Gold、跨领域/组合 OOD、角色反转、顺序置换、上下文干预、反事实与强基线对照仍是能力验收门槛。


## 历史项目定位快照（2026-11-19，已被 2026-12-04 CPG-EI 定位取代）

> 以下段落仅保留历史决策背景，不再代表当前项目定位；当前以本文顶部 CPG-EI 方向校准为准。

Zhouyi-AI 以**类象认知**为第一研究主线：从观测中取象、按任务形成类别、辨析类别边界、发现跨域对应、推类迁移，并根据证据与反例持续修正。类象不是词面相似或静态标签匹配，而是对形态、属性、功能、关系、过程、时空、势及其综合结构进行可解释、可验证的抽象。

易象、周易经典、八卦、五行及其他传统知识体系是类象引擎可接入的领域知识源和结构先验，不构成类象能力的封闭边界。CPG-EI、SROK、动态超图、关系代数和持久化系统均属于实现类象认知的计算基础；只有能改善类象发现、立类、迁移、推演或修正的成果才占用核心研发优先级。

项目当前仍是由多个原型组成的研究工程，不能宣称已经具备完整自主类象学习、通用认知或 Transformer 替代能力。

## 历史集成基线（更新前快照：2026-11-19）

- 集成分支：`dev`；稳定分支：`main`。
- 类象代码集成检查点：`e7840d2ea9393b5781ae71db9d62e24f8794f4f0`（PR #613 active review queue squash merge）；其前的 PR #612 合并提交 `3e4f441` 整仓工作流 #46012208888 已全部成功（unit-tests、E12-A6/M2 RSS、四尺度训练、困难负例 smoke、Orchestrator CLI）；PR #613 exact-head 工作流 #46013654515 也成功。PR #614 是对困难负例模型精确跨度边界的回归修复，正在 exact-head 验证；`main` 未修改。
- 近期已合并 PR #543（类象认知核心）、#544–#551（计算、循环模型、记忆与检索支撑）、#605（统一类象闭环）、#607（SROK 结构关系训练）、#611（类象训练框架与困难负例对比学习）、#612（三阶关系对照测试）。#611/#612 exact-head tests 均成功；合并后整仓集成结果仍须单独验收。
- #539 的强杀测试验证 SQLite 权威事件提交后、scratch-state mutation 前进程退出，再由新进程恢复；它不等同于断电、磁盘故障或完整 checkpoint 验收。
- `9452d6f` 的整仓 `tests` 工作流 #44390349072 已完成：`unit-tests` 与 `detect-research` 均 success，研究评估矩阵按路径条件 skipped；该结果验证的是代码提交 `9452d6f`，不是后续仅修改路线图的 `f4f5317`。
- 当前研发重点已调整为类象主线：先整合观象/取象/立类/比类/推类/验类/修类；再补齐真实数据与独立标注、跨域泛化和端到端学习闭环。E12-A6、M1/M2、N0.10、CPG-EI 作为支撑能力按类象关键路径调度；易象古籍 Gold 建设作为重要领域数据分支。


## 能力状态

| 工作流 | 已落地 | 尚未通过的关键验收 |
|---|---|---|
| **原生结构/语言模型（Stage E）** | 原生结构编码器、UTF-8 byte causal GRU + Classiang slot workspace、M19/M2/M1 exact-span Gold-gated trainer、train/dev/locked-test 隔离、checkpoint digest 与独立 locked-test evaluator；PR #627 已合并，exact-head 专项和整仓 CI 全部成功 | Gold 训练尚未运行（Gold=0）；结构编码器手工梯度与 PyTorch 语言分支无端到端联合梯度；缺生产 tokenizer/流式长上下文、真实古籍困惑度与语言质量、多种子和跨域科学验收 |
| **类象认知主线** | `classiang_engine.py` 任务条件取象、证据约束立类、成员拒绝/弃权与反例局部修订；`classiang_pipeline.py` 统一比较、关系映射和 fail-closed 迁移门；`classiang_learning.py` 监督式文本跨度学习；`classiang_learning_workflow.py` 审阅反馈再训练、跨域评估与候选发现；PR #613 新增基于熵/间隔的证据保真主动审阅队列（pending_review，不自动生成 Gold）；SROK 三阶 parity/随机标签控制（#612） | 仍缺许可清晰、独立标注的真实多域 Gold 集、真实跨域端到端迁移验收、自动语义特征提议质量、类别拆分/合并与原生像素级感知。CI 合并后报告发现 contrastive smoke 的精确跨度召回为 0（标点扩展边界），PR #614 正在修复；四尺度 NB 的 1.0 指标仅来自合成模板，不证明语义泛化。 |
| ZPCM / E12-A6 | 追加式权威事件日志、SQLite 持久化、事件摘要校验、授权 receipt/nonce 唯一索引、候选历史索引和授权历史 keyset 分页；候选/证据/动作投影与 high-water/count 元数据由同事务触发器维护；`PersistentLifecycleLedger` 使用临时 SQLite scratch state，普通写入不再 deepcopy 全账本；新增持久 checkpoint v2：事件前缀 digest、授权投影 digest、snapshot header digest、分类型有界 page、page digest/manifest digest；checkpoint 发布在 `BEGIN IMMEDIATE` 事务内原子完成；恢复校验通过后从 checkpoint 高水位只做 suffix 语义重放，损坏时回退权威日志全量重放 | checkpoint 的事件前缀完整性校验仍扫描 O(N) 权威事件，故不是 O(1) 启动；scratch state 仍是进程级临时库；50 万条合成候选历史中 checkpoint 恢复约 21.58 秒、全量重放约 26.27 秒，峰值 RSS 均约 31 MiB，ZPCM 初始化另约 12.6 秒；当前分页 checkpoint exact-head 完整测试、发布中断/磁盘故障、并发 adapter、清理失败及生产事件混合负载仍待验收 |
| M1 数据摄取 | UTF-8 分块读取、Manifest、Chunk Digest、SQLite 持久化、恢复和有界 chunk 读取 | 跨 Chunk tokenizer 一致性、整篇 reference 对照、大文本吞吐与 RSS exact-head 报告 |
| M2 Observation | Observation DTO、EvidenceRef、Lazy Store、SQLite 索引、Keyset Paging、来源校验与重启恢复 | 大规模 RSS 实测、Gold 标注、语义提取质量、abstention 与独立标注评估 |
| N0.10 / SROK | SROK 组合内核、LearnableSROK、JSONL 流式/out-of-core runner、SQLite 元数据、checkpoint 恢复、locked-test 评估与 RSS 工具；`20bd82b` exact-head 整仓测试和百万行专项工作流均成功；1K/10K/100K/1M 每 split 均执行两轮训练，1M 每 split（总计 200 万行）耗时 201.286 秒，峰值 RSS 27,508 KiB（相对基线 +5,348 KiB），loss 1.3863→0.7705，dev 100 万行完成流式读取 | 该结果来自合成数据，不能证明真实任务准确率/泛化；仍需独立验证 group-disjoint split、恢复一致性、materialized oracle 数值一致性，以及更丰富训练预算下的学习效果 |
| CPG-EI | 已集成有限语法符号搜索、混合算子发现、经验贝叶斯 few-shot、优化器/motif 诊断及 1,600 教师族扩展语料（#517、#520、#528）；#528 三种子 locked test 的 16/32/64 support bit accuracy 为 92.60%/98.55%/99.51%，优于多数类基线；混合算子有限候选发现报告 99.9707% bit accuracy、99.5313% 真值函数恢复率；组合语法 OOD 符号基线 68.95%，全多项式 46.68%，符号支持混合 56.84%（#517）；#529 类象关系保持 OOD 基准及 #530 易象状态编码/配对校验已合并 dev | 上述均为有限合成语法/规则族结果，few-shot 仍是符号经验贝叶斯而非神经 meta-learner；组合 OOD 仍有明显误差。非有限语法跨族学习、强预算匹配基线、更深组合 OOD、真实多域 Gold 类象数据及易象先验独立消融仍未完成；不得外推为真实语义或因果能力 |
| 易象 / Yixiang（领域知识源） | 卦爻编码、状态转移、五行关系、经典文本与结构保持映射原型 | 真实古籍 Gold 语料、独立标注/仲裁、页码来源追踪、消融、因果/语义层级验证和真实任务评估；不得将领域规则硬编码为通用类象边界 |
| 集成编排 | Orchestrator、实验协议、测试与工作流自动化 | 证据摄取→表征→候选发现→学习→评估→生命周期持久化的完整 clean-checkout E2E 闭环 |

## 优先级与交付门禁

### P0 — 类象认知闭环（最高优先级）

1. 统一 `observe → select_aspect → form_class → compare → transfer/infer → verify/revise` 的领域无关协议；易象仅通过知识源/先验接口接入。
2. 将八类类象维度统一为可扩展、多标签的特征视图；明确维度标签不是类别结论，表面相似不能代替关系/机制保持。
3. 新增 `prototype/classiang_engine.py` 作为统一符号 MVP：任务条件取象、正负例差异立类和证据门控；将 `analogy.py`、`dynamic_analogy.py`、`yixiang_formation.py`、M56/M58 原型逐步纳入统一接口，保留旧 API 兼容适配。
4. 形成可审查的类象候选与类别版本：对象/域、任务目的、特征选择理由、关系映射、适用条件、证据谱系、反例、未知/拒绝状态及修订历史。
5. 已完成的符号阶段包括任务条件特征筛选、正负例立类、三态成员判断、跨域关系映射评估、观测比较和证据约束的局部反例修订（PR #605）。PR #611 增加监督式文本跨度学习、分组隔离验证、审阅反馈、四尺度合成训练和困难负例对比学习；PR #612 增加实际 LearnableSROK 三阶交互、低阶消融、角色置换和随机标签控制。下一步转向真实 Gold 数据、独立标注、跨域迁移和语义特征质量验证。不得把合成结果或上游人工特征标注宣称为自主语义理解。
6. 验收至少覆盖：高表面相似但结构不兼容、低表面相似但关系保持、任务/上下文变化、关系反转、开放集新类、类别边界、反例导致的局部修订、跨域与组合 OOD。
7. 建立无类象机制、表面相似、特征匹配、关系图匹配、机制/过程匹配及可学习模型的同输入、同数据拆分、预算匹配基线；报告拒绝质量、校准、迁移收益和成本。

**完成定义：** 类象闭环必须在至少一个真实任务域和独立留出域上端到端运行；所有预测保留证据与决策轨迹，错误类象可拒绝，反例可触发有范围的修订。合成基准只能证明受控协议，不代替真实域验收。

### P1 — 工程持久化与可恢复性

1. 将 `memory_events` 保持为唯一权威事件源；SQLite current-state projection 只能是可重建投影。
2. candidate、evidence、action 当前状态投影已落地；补齐候选-证据、动作-证据关系的高效查询索引（按实际查询负载选择规范化表/索引），action_id 与 candidate_id 必须保持独立字段。
3. 当前投影元数据已记录 schema、lifecycle high-water sequence 和 event count；checkpoint v2 已增加权威事件前缀 digest、授权投影 digest、页面 digest manifest；projection generation 和完整版本迁移门禁仍需补齐。
4. 持久 checkpoint v2 已实现：先验证权威事件前缀和页面摘要，再将 checkpoint 状态流式 hydrate 到临时 SQLite scratch state，仅对 checkpoint 之后的 suffix 做语义重放；checkpoint 缺失/损坏时回退全量权威事件重放。当前前缀 digest 仍需 O(N) 扫描，因此只减少语义重放，不构成 O(1) 启动；下一步应评估可验证的分段事件链摘要/持久投影 generation，不能牺牲篡改检测。
5. append 与 candidate/evidence/action 投影已通过 SQLite 触发器置于同一事务；checkpoint 页面与 manifest 元数据也在单个 `BEGIN IMMEDIATE` 事务内发布。仍需针对 checkpoint 发布中断、磁盘故障和并发恢复增加故障注入；保留 E09 receipt/nonce、split、状态迁移、幂等和 digest 约束。
6. 保留 `ledger`/`snapshot()` 作为显式 O(total state) 兼容导出接口，普通启动和按需读取不得隐式调用。
7. 已完成的 OS 观测：E12-A6 mixed history 在 1K/10K/50K records（3K/30K/150K events）峰值 RSS 约 28.8 MB，恢复吞吐约 16.8K events/s；M2 candidate store 在 1K/10K/50K/100K records 峰值 RSS 约 33.3/35.8/38.2/38.2 MB，point lookup 约 0.82–0.86 ms，64-record 首屏约 29 ms，逐条 keyset stream。均为 GitHub Linux fresh-process 合成观测；尚缺 500K 规模、Python allocation/SQLite cache-page 细分、生产事件分布及设备侧复测。

**完成定义：** 不以“存在 SQLite 表”或单元测试通过作为完成；必须有 exact-head 测试、重建/崩溃测试和 OS RSS 结果。

### P2 — 数据管线与训练规模

1. M1：定义 tokenizer 跨块状态协议，使用 whole-document reference 做边界一致性验证。
2. M2：补齐 Gold Annotation、来源证据、语义单元和 abstention 的独立评估。
3. N0.10：增加版本化数据 Manifest、source/world/rule-family group-disjoint split 和数据摘要校验。
4. 将 locked-test 标签隔离在训练进程之外；训练、验证和最终评估使用明确的数据边界。
5. 在固定预算下比较 unary、pairwise、高阶 SROK、参数匹配 MLP、compute 匹配图模型、exact oracle 与不同 beam 宽度。
6. 报告多种子均值/方差、coverage、abstention、预算耗尽、参数量、耗时和峰值 RSS。

**完成定义：** 规模测试必须在目标规模真实执行；不把 benchmark 工具或小样本 smoke test 作为百万行通过证明。

### P3 — CPG-EI / SROK 计算支撑与泛化

1. 将候选生成、候选评价、结构选择和跨域泛化分开度量。
2. 从固定候选枚举推进到预算约束的候选提议机制，并保留规范化、去重、可证伪和证据来源。
3. 实现神经/非有限语法 meta-learner；与符号经验贝叶斯、MLP 等强基线在同数据、同预算下比较。当前三种子组合 OOD 结果中全多项式和符号支持混合均未胜过符号搜索，应先诊断假设空间、训练预算和表示偏差，不以参数规模推断学习能力。
4. 扩大组合深度和规则族 OOD；固定 train/dev/locked-test 隔离，至少多种子复现。
5. 对 truth-function、operator、exact-rule 分层报告，处理结构等价别名。

**完成定义：** 不以有限语法符号搜索的高准确率宣称神经跨族学习或开放域关系发现已完成；组合语法 OOD 与 held-out-family zero-shot 必须分开报告。

### P4 — 易象及其他领域知识源验证

1. 建立许可清晰、版本固定、可追溯到书名/版本/页码/段落的古籍 Gold 语料。
2. 至少双人独立标注并仲裁，记录歧义和异文。
3. 分别检验结构同构、统计不变性、语义类比和因果等价，不跨层级推断。
4. 对无先验、随机编码、可学习编码、结构编码、传统关系先验进行预算匹配消融。
5. 发布错误案例、负结果和复现协议。

**完成定义：** 编码正确不等于解释正确；合成规则有效不等于真实古籍映射有效。

### P5 — 系统集成与发布

- 建立 clean checkout 的端到端路径：数据/证据摄取 → 类型化表征 → 候选生成 → 学习/筛选 → locked evaluation → 生命周期持久化 → 可追溯报告。
- 固定 API/schema 版本、运行配置、数据摘要、随机种子和代码 SHA。
- 验证可恢复、权限边界、资源预算、可观测性和故障关闭。
- 先完成 dev 验收，再进行发布审查；不得仅因 CI 通过就自动合并到 main。

## CI 与 PR 收敛原则

- `dev` 是唯一集成目标；禁止为同一功能继续制造平行长期分支。
- CI 以变更路径触发必要专项检查；全量测试保留为集成门禁，重型研究实验只在相关代码/数据变化时运行。
- 同一分支旧运行可取消；不得通过删减必要断言或跳过失败测试来“优化 CI”。
- 对开放 PR 先按 diff 与 dev 基线分类：已覆盖、被替代、仍有独立价值、依赖未满足、纯实验/过时。未完成逐项核对前不批量 merge/close/delete。
- 历史 PR 的 predecessor-head 成功不能代替当前 exact-head 验证。

## 当前未完成声明

截至 2026-11-29，A–F 仍未整体验收。A–D 已有类象、CPG-EI、证据和数据工程资产，但真实历史 Gold 仍为 0；E 已合并原生结构/语言工程基线和 Gold-gated byte-LM 训练入口，但没有真实古籍训练权重，结构—语言端到端联合梯度、生产 tokenizer/长上下文、目标设备基准仍未完成；F 的多种子组合 OOD、source-family-held-out、关系顺序反转、跨域迁移、反例修订和强基线对照尚未完成。E12-A6 checkpoint 前缀完整性仍需 O(N) 扫描；N0.10 的 2M 行结果和 CPG-EI 现有结果均为合成/受控实验，不证明真实语义泛化。类象闭环和易象真实案例仍须独立标注与仲裁。任何项目完成度表述必须保留这些边界。
