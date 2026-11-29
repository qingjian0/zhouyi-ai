# 古籍类象来源目录

- `classical_yixiang_source_catalog.json`：Zhouyi-AI 第一版传统古籍候选来源目录，共 150 个候选作品条目（跨领域候选来源持续扩充）。
- 清代以前材料为研究主体；清代及清以后条目仅用于辑佚、校勘、目录补漏和现代学术审查。
- 所有条目初始状态均为 `candidate_not_ingested`。这表示已纳入候选书目，不表示原文已经下载、校勘、逐篇索引或完成语义标注。
- 入库时必须补齐可靠底本、版本信息、篇章定位、原文转录状态、异文和许可信息。关键主张需定位到具体段落。
- 不允许根据书名或后世注释自动生成古义；不允许将晚出解释回填为早期文本原义。

来源目录由 `schemas/classical-yixiang-source-catalog.schema.json` 描述，`tests/test_classical_yixiang_catalog.py` 检查 JSON 可解析性、来源 ID 唯一性与史料状态边界。来源 ID 使用稳定的小写 ASCII 标识符，不以中文书名或空格作为机器键。

主规范见 [传统古籍类象研究总纲与语料建设规范](../docs/CLASSICAL_YIXIANG_CORPUS_AND_RESEARCH_PROTOCOL.md)。

## 结构化语料与来源目录的区别

`classical_yixiang_source_catalog.json` 是候选作品/篇章目录；它不表示文本已入库或已校勘。具体短引与主张级证据记录保存在 `classical_xiang_corpus.v0.1.json`，其格式见 `../schemas/classical-xiang-corpus.schema.json`。只有完成底本定位、文本核验和审核的条目才能升级状态。

## 上游古籍复用

第一批 16 部古籍的上游文件映射见 `upstream_classical_gold_reuse_v1.json`，自动暂存与 M1 候选导入见 `../prototype/upstream_classical_corpus.py`。

- Gujilab 已有结构化 JSON 的 8 部作品（含《中庸》）进入 M1 候选文本暂存；周易内容仍需分离经文与注释层。
- Early Chinese Texts / Kanseki Repository（ECT-KRP）提供另外 7 部作品：《荀子》《道德经》通行本、《庄子》《墨子》《韩非子》《管子》《吕氏春秋》。固定版本与逐书 JSONL 映射见来源清单；其 CC BY-SA 4.0 要求保留来源署名，改编再发布时遵守相同许可。
- Cinaclassics 的 7 部 Markdown 仅作为 rights-pending 交叉核对来源，不再作为这批作品的默认采集源，也不进入 M1。
- 《周易十翼》已有独立十篇 JSON 候选（muyen/decoding-iching），但其 CC BY-NC-SA 4.0 许可限制较强，只进入 rights-pending 隔离区，不进入 M1 或训练；禁止从混合周易内容中自动拆分。
- 当前 16 部中，15 部（8 部 Gujilab + 7 部 ECT-KRP）可进入 M1 候选文本暂存；《周易十翼》因 CC BY-NC-SA 4.0 仍隔离。上游文本、候选目录、M1 证据和正式 Gold 是不同状态；任何上游文件都不会自动成为 Gold。
