# 古籍类象来源目录

- `classical_yixiang_source_catalog.json`：Zhouyi-AI 第一版传统古籍候选来源目录，共 190 个候选作品条目（跨领域候选来源持续扩充）。
- 清代以前材料为研究主体；清代及清以后条目仅用于辑佚、校勘、目录补漏和现代学术审查。
- `ingestion_status=candidate_not_ingested` 表示尚未升级为权威来源 Gold/已审定原典，不表示文本尚未下载或未进入 M1 候选证据库。批量下载、M1 候选入库、文本种子和正式 Gold 准入是不同状态，分别记录在上游复用清单与采集产物中。
- 入库时必须补齐可靠底本、版本信息、篇章定位、原文转录状态、异文和许可信息。关键主张需定位到具体段落。
- 不允许根据书名或后世注释自动生成古义；不允许将晚出解释回填为早期文本原义。

来源目录由 `schemas/classical-yixiang-source-catalog.schema.json` 描述，`tests/test_classical_yixiang_catalog.py` 检查 JSON 可解析性、来源 ID 唯一性与史料状态边界。来源 ID 使用稳定的小写 ASCII 标识符，不以中文书名或空格作为机器键。

主规范见 [传统古籍类象研究总纲与语料建设规范](../docs/CLASSICAL_YIXIANG_CORPUS_AND_RESEARCH_PROTOCOL.md)。

## 结构化语料与来源目录的区别

`classical_yixiang_source_catalog.json` 是候选作品/篇章目录；它不表示文本已入库或已校勘。具体短引与主张级证据记录保存在 `classical_xiang_corpus.v0.1.json`，其格式见 `../schemas/classical-xiang-corpus.schema.json`。只有完成底本定位、文本核验和审核的条目才能升级状态。

## 上游古籍复用

第一批 95 个来源工作项的上游文件映射见 `upstream_classical_gold_reuse_v1.json`，自动暂存与 M1 候选导入见 `../prototype/upstream_classical_corpus.py`。

- Gujilab 已有结构化 JSON 的 30 部作品（含《中庸》及新增经史子文本）进入 M1 候选文本暂存；周易内容仍需分离经文与注释层。
- Early Chinese Texts / Kanseki Repository（ECT-KRP）提供完整64部作品：《荀子》《道德经》通行本、《庄子》《墨子》《韩非子》《管子》《吕氏春秋》。固定版本与逐书 JSONL 映射见来源清单；其 CC BY-SA 4.0 要求保留来源署名，改编再发布时遵守相同许可。64部中与Gujilab不重复的文本以独立许可区交付；与Gujilab重叠的文本仅作M1异本候选另行进入 `source_text_seed/cc_by_sa_4.0/`，与 CC0 种子物理分开，并分别按来源家族切分。
- Cinaclassics 的 7 部 Markdown 仅作为 rights-pending 交叉核对来源，不再作为这批作品的默认采集源，也不进入 M1。
- 《周易十翼》复用 Gujilab《周易》69 条来源记录，按标记提取为十个独立 M1 候选层（彖传上下、象传上下、系辞上下、文言、说卦、序卦、杂卦）；保留原始记录 ID 与父记录映射。该拆分是候选层整理，不等于独立校勘或 Gold。Muyen 的 CC BY-NC-SA 4.0 版本仅保留为隔离备选，不进入默认采集。
- 当前95个来源工作项进入M1候选暂存：30部Gujilab结构化文本 + 1个由《周易》来源拆分的十翼层集合 + ECT-KRP完整64部。新增Gujilab范围包括大学、公羊传、穀梁传、孝经、尔雅、说文解字、二十四史前十五史及资治通鉴。穀梁传来源包含Wikisource CC BY-SA链路，周易经注仍混合，二者均从CC0-only种子中排除。说文原始文本含□的记录保留在M1，但从清洁文本种子中排除；资治通鉴卷258已知字误只标记、不静默修订。当前种子保留9,983条CC0原文记录/28部作品；ECT-KRP中与Guji作品重叠的异本只进M1候选库，其余独有作品进入CC BY-SA独立文本分区，两组各自按来源家族隔离切分；合计10,204条记录/35部作品。所有内容仍是来源文本候选，不自动成为类象语义Gold或训练授权；十翼来源的层次拆分和底本仍需复核。
