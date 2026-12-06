# 古籍类象来源目录

- `classical_yixiang_source_catalog.json`：Zhouyi-AI 第一版传统古籍候选来源目录，共 177 个规范作品条目（跨领域候选来源持续扩充）。
- 清代以前材料为研究主体；清代及清以后条目仅用于辑佚、校勘、目录补漏和现代学术审查。
- `ingestion_status=candidate_not_ingested` 表示尚未升级为权威来源 Gold/已审定原典，不表示文本尚未下载或未进入 M1 候选证据库。批量下载、M1 候选入库、文本种子和正式 Gold 准入是不同状态，分别记录在上游复用清单与采集产物中。
- 入库时必须补齐可靠底本、版本信息、篇章定位、原文转录状态、异文和许可信息。关键主张需定位到具体段落。
- 不允许根据书名或后世注释自动生成古义；不允许将晚出解释回填为早期文本原义。

来源目录由 `schemas/classical-yixiang-source-catalog.schema.json` 描述，`tests/test_classical_yixiang_catalog.py` 检查 JSON 可解析性、来源 ID 唯一性与史料状态边界。来源 ID 使用稳定的小写 ASCII 标识符，不以中文书名或空格作为机器键。

主规范见 [传统古籍类象研究总纲与语料建设规范](../docs/CLASSICAL_YIXIANG_CORPUS_AND_RESEARCH_PROTOCOL.md)。

《老子》/《道德经》统一使用 `laozi` 规范作品 ID；`daodejing` 保留为指向 `laozi` 的兼容别名，不形成第二个作品或来源家族。传世本、马王堆帛书乙本、郭店楚简及河上公注/王弼注分别作为独立文本见证或注释层管理。

## 结构化语料与来源目录的区别

`classical_yixiang_source_catalog.json` 是候选作品/篇章目录；它不表示文本已入库或已校勘。具体短引与主张级证据记录保存在 `classical_xiang_corpus.v0.1.json`，其格式见 `../schemas/classical-xiang-corpus.schema.json`。只有完成底本定位、文本核验和审核的条目才能升级状态。

## 上游古籍复用

第一批 95 个来源工作项的上游文件映射见 `upstream_classical_gold_reuse_v1.json`，自动暂存与 M1 候选导入见 `../prototype/upstream_classical_corpus.py`。

- Gujilab 已有结构化 JSON 的 30 部作品（含《中庸》及新增经史子文本）进入 M1 候选文本暂存；周易内容仍需分离经文与注释层。
- Early Chinese Texts / Kanseki Repository（ECT-KRP）提供完整64部作品：《荀子》《道德经》通行本、《庄子》《墨子》《韩非子》《管子》《吕氏春秋》。固定版本与逐书 JSONL 映射见来源清单；其 CC BY-SA 4.0 要求保留来源署名，改编再发布时遵守相同许可。其中与Gujilab不重复的50部作品（705条非空记录）进入独立 CC BY-SA 4.0 分区；14部重叠异本只保留在M1，不重复进入种子。两个许可分区物理隔离，分别按来源家族切分。
- Cinaclassics 的 7 部 Markdown 仅作为 rights-pending 交叉核对来源，不再作为这批作品的默认采集源，也不进入 M1。
- 《周易十翼》复用 Gujilab《周易》69 条来源记录，按标记提取为十个独立 M1 候选层（彖传上下、象传上下、系辞上下、文言、说卦、序卦、杂卦）；保留原始记录 ID 与父记录映射。该拆分是候选层整理，不等于独立校勘或 Gold。Muyen 的 CC BY-NC-SA 4.0 版本仅保留为隔离备选，不进入默认采集。
- 当前95个来源工作项进入M1候选暂存：30部Gujilab结构化文本 + 1个由《周易》来源拆分的十翼层集合 + ECT-KRP完整64部。新增Gujilab范围包括大学、公羊传、穀梁传、孝经、尔雅、说文解字、二十四史前十五史及资治通鉴。穀梁传来源包含Wikisource CC BY-SA链路，周易经注仍混合，二者均从CC0-only种子中排除。说文原始文本含□的记录保留在M1，但从清洁文本种子中排除；资治通鉴卷258已知字误只标记、不静默修订。当前种子交付9,983条CC0原文记录/28部作品，另有705条CC BY-SA原文记录/50部独有作品；两组各自按来源家族隔离切分，合计10,688条记录/78部作品。14部ECT-KRP异本只进M1候选库，不进入种子。所有内容仍是来源文本候选，不自动成为类象语义Gold或训练授权；十翼来源的层次拆分和底本仍需复核。

- `laozi_ai_candidate_claims_v1.json`：基于固定 ECT-KRP `KR5c0057.jsonl` 的 15 条《老子》AI 类象主张候选；派生文件明确标记 CC BY-SA 4.0，保留署名、原文记录、精确片段与偏移、解释边界。它们尚未提交 M19、未校验底本/独立见证、无 M2 Gold spans/权利回执，不得当作 Gold 或训练数据。详见 `../docs/LAOZI_AI_CANDIDATE_CLAIMS_V1.md`。
- `laozi_tls_source_audit_v1.json`：已解析 `BASEEDITION=tls` 为 TLS（汉学文典）数字整理层，并记录 TLS 自身披露的 A/B/C 复合来源、TEI 编辑状态与不同范围的许可证声明。它不把复合数字文本冒充单一刊本，也不改变 Gold/训练准入状态。详见 `../docs/LAOZI_TLS_SOURCE_AUDIT_V1.md`。
- `classical_six_work_ai_candidate_claims_v1.json`：复用 ECT-KRP 固定 CC BY-SA 4.0 来源，为荀子、庄子、墨子、韩非子、管子、吕氏春秋批量生成 30 条 AI 类象候选，引用 24 条去重来源记录，保留精确片段/字符与 UTF-8 偏移、源 blob、解释边界和既有 M19 生成器规则推导的定位键（实际队列成员身份未核实）；全部非 Gold、非训练资格。详见 `../docs/CLASSICAL_SIX_WORK_AI_CANDIDATE_CLAIMS_V1.md`。
- `classical_twelve_work_ai_candidate_claims_v1.json`：复用固定 ECT-KRP CC BY-SA 4.0 来源，为周礼、国语、战国策、淮南子、论衡、公孙龙子、孙子、山海经、周髀算经、逸周书、说苑、太玄经批量生成 48 条 AI 类象候选，固定 18 条去重来源记录、精确引文和双重偏移；注释混层来源明确保持隔离，全部非 Gold、非训练资格。详见 `../docs/CLASSICAL_TWELVE_WORK_AI_CANDIDATE_CLAIMS_V1.md`。
- `m67/zhouyi_sibu_congkan_edition_identity_v1.json`：区分《周易》四部丛刊影印本、目录所载涵芬楼宋刊底本、146页DJVU数字扫描及页9/10 URL定位；同一丛书中的《周礼》另据明翻宋岳氏本影印，不得套用同一底本。仅为书目来源链，原页图像像素、原叶定位与项目外交式转录仍未取得/核验，非 Gold。
- `classical_twelve_work_ai_candidate_claims_b_v1.json`：第三批复用 ECT-KRP，新增潜夫论、竹书纪年、春秋繁露、法言、风俗通义、商君书、列子、新语、大戴礼记、释名、晏子春秋、吴越春秋 48 条 AI 候选，18 条去重来源记录；明确注释/编纂/神异层风险及 M19 队列成员身份未核实，全部非 Gold、非训练资格。


### AI candidate-to-M19 membership audit

`classical_ai_candidate_m19_membership_audit_v1.json` binds the 141 AI candidates to the actual 16-work M19 artifact: 45 candidates resolve to 39 existing case IDs; 96 belong to additional works outside the current queue. This confirms queue membership only. All remain unreviewed and non-Gold.


## 文本闭环效率与止损

真实古籍闭环按 [Git 复用优先与 1.5× 止损规则](../docs/CLASSICAL_TEXT_FIRST_STOP_LOSS_POLICY_V1.md) 执行。先复用固定 commit 的文本、M1/M2 证据、既有候选和审核队列；同阶段单书主动处理时间超过此前已完成可比作品平均值的 1.5 倍，立即停止当前批次、保留已有成果并转向下一部。机器可读计时台账：`../ops/classical-text-stop-loss-ledger-v1.json`。


### 2026-12-02 全库批处理审计

本轮已对现有 M1/M19 artifact 执行全量字节完整性核验；16 部作品、756 条 M19 队列记录均已纳入批次盘点。详见 [全库批处理审计](../docs/CLASSICAL_BATCH_AUDIT_2026-12-02.md)。


### 2026-12-04 GPT-6《荀子》文本候选二次语义审阅

`classical_m19_xunzi_ai_second_pass_review_2026-12-04.json` 对既有 8 条 M19 已接受精确片段候选执行 GPT-6 第二轮语义与上下文审阅：6 条保留为有边界候选，1 条标记“傳/得”内部异文待核，1 条保留但明确“傳曰”引述边界。该审阅仅为 AI 评议，不修改原 M19 决定、来源状态、M1/M2、权利回执或准入状态；实体见证核验仍为 0，Gold/训练资格仍为 0。


## 独立 Git 文本见证（候选，非 Gold）

- `external/cc-by-sa-4.0/nopuzzle-zhiyi/classical-text.json` 与 `classical-wings.json`：复用 NoPuzzle/zhiyi 固定提交 `9c88a30a2f625286fa8bae5127d16765199cf917` 的现成 UTF-8 文本资产，分别包含 64 个卦记录、384 条爻辞文本，以及 64 个卦级传文记录和 5 篇通论。逐页 oldid、版本说明和 CC BY-SA 4.0 署名链保留在原始 JSON 中。
- 该来源是独立数字转写见证，不是校勘定本；现已通过 `prototype/nopuzzle_zhouyi_witness.py` 拆分为 12 个文本层、296 条层级候选记录，并接入现有 SQLite M1，逐条保留 UTF-8 字节跨度、字段映射和 SHA-256。M1 仅为不可变候选证据存储；M2 Gold span、独立盲审、仲裁、训练用途权利回执和 Gold/训练准入仍未完成。根目录 MIT 许可不覆盖该目录的 CC BY-SA 4.0 数据文件。
- 完整署名、固定 commit、上游 blob SHA 与使用边界见 `external/cc-by-sa-4.0/nopuzzle-zhiyi/SOURCE-NOTICE.md`。


## 《周易》与《老子》核心原典多版本文本注册表

- `core_classical_text_witness_registry_v1.json` 是两部核心原典的机器可读来源注册表。规范作品 ID 分别为 `zhouyi` 和 `laozi`；`daodejing` 仅为 `laozi` 的别名。每个文本版本按独立 witness/source-family 登记，不把不同版本合并成一份“标准文本”。
- `external/cc-by-sa-4.0/ect-krp-laozi/KR5c0057.jsonl` 已归档固定 ECT-KRP commit 的《老子》81章纯文本，保留原始 JSONL 记录边界。上游文件 Git blob SHA-1 为 `14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5`，CC BY-SA 4.0；上游已去除标点、空白、旁注和非汉字，故它是清洁计算文本而非外交式转录。署名、版本和训练准入边界见同目录 `SOURCE-NOTICE.md`。
- 马王堆帛书甲本、乙本已分别登记为独立来源家族，并固定 Wikisource 文本修订号：甲本 oldid=11135289、乙本 oldid=11135282。它们是可直接读取的文本转录入口，不需要 OCR；但固定修订的原始字节、项目 SHA-256 和逐栏映射尚未归档，项目级逐字校核未完成，因此仍是已定位、未归档候选。
- 郭店甲乙丙组及 TLS 复合 TEI 只保留来源发现/审计状态。TLS 的 A/B/C 组件不能合并成一个物理见证；ECT-KRP 与其同源/派生的包装版本不能重复计为独立见证。
- 所有已归档或待获取文本目前均不自动成为 Gold 或训练数据。训练前仍须通过项目现有的对象级来源、许可/用途回执、数据分区与防泄漏门禁。


### 2026-12-04 GPT-6 对既有 M19 候选复用建议的文本预审

`classical_existing_claims_gpt6_text_only_review_2026-12-04.json` 复用 M19 队列 artifact 15501282259 中的 16 条既有候选建议，并对照对应 M1 绑定文本及其上下文执行 GPT-6 单模型语义预审：11 条保留为候选、4 条建议修订后再复用、1 条因《墨经》句读/术语问题暂缓。该报告不是两名独立审阅者或独立仲裁结果，不修改 M19 状态、来源认证、权利回执、M2 Gold spans 或训练资格；Gold 与训练资格仍为 0。


## Core-16 批量原文定位（2026-12-06）

- `classical_core16_batch_inventory_v1.jsonl`：645 条来源记录索引，固定 11 个未排除来源候选的 commit/blob；另 5 部明确四库本只保留排除记录。
- `classical_core16_text_unit_inventory_v1.jsonl`：2,880 条文本单元定位记录，分别用 JSONL 行字段或 JSON Pointer 回链原始文本；不复制原文，不自动分层，不赋予 Gold/训练资格。
- 汇总报告：`classical_core16_batch_inventory_report_v1.json`、`classical_core16_text_unit_inventory_report_v1.json`。分类口径明确区分 4 部非四库来源描述已识别、1 部谱系待解析、6 部来源/底本未决、5 部四库排除。


### 《周易》ECT-KRP 经传结构候选

- `zhouyi_ect_source_record_structure_v1.jsonl`：固定 KR1a0001 上游文件 69 条记录的结构索引；按源文本符号序列识别 64 个卦条目候选和 5 个十翼篇章候选。
- `zhouyi_ect_explicit_marker_segments_v1.jsonl`：按“彖曰 / 象曰 / 文言曰”显式标记拆出的 578 个 UTF-8 解码字段候选区间。
- 第 18、29、39 条的多余前置卦符异常原样保留；没有改写原文。偏移只在解码后的 text 字段内，不是 JSONL 文件字节偏移。全部非 Gold、非训练资格。
- 结构复算器：`../prototype/zhouyi_ect_record_segmenter.py`；Schema：`../schemas/zhouyi-ect-record-structure.schema.json`、`../schemas/zhouyi-ect-marker-segment.schema.json`。
