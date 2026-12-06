# Core-16 原生文本单元定位索引 v1

## 本批实现

- 对 11 个未被目录明确排除的来源候选，逐个重取固定 commit 的原始文件并核对 Git blob SHA-1。
- 从 645 条来源记录建立 **2,880 个文本单元定位**：JSONL 原文记录字段、四书章节段落、诗经诗篇/章段。
- 合计 526,537 个 Unicode code points；解码后字段 UTF-8 长度合计 1,579,572 bytes。该长度不是原始 JSON/JSONL 文件中的 byte offset。
- 每条记录保存来源仓库、commit、path、blob SHA、JSONL 行号或 JSON Pointer、上游记录 ID、章节/题目结构字段和单元长度。
- 不复制正文内容，不做规范化，不推断经/传/注层次，不生成 Gold/训练样本。

## 单元粒度

| 单元类型 | 数量 | 说明 |
|---|---:|---|
| source_record_text | 304 | ECT-KRP 原始 JSONL 的单条 text 字段；只是上游记录边界，不擅自认定为篇/章 |
| paragraph | 1,257 | 大学、中庸、论语、孟子 JSON 中的 paragraphs 数组元素 |
| poem_stanza | 1,319 | 诗经 JSON 中 content 数组元素，保留诗题、国风/雅/颂和 section 元数据 |
| **总计** | **2,880** | 每个单元均可回到固定上游文本字段 |

## 使用文件

- `data/classical_core16_text_unit_inventory_v1.jsonl`：逐文本单元定位记录。
- `data/classical_core16_text_unit_inventory_report_v1.json`：逐书计数、文本单元类型、来源分类及状态边界。
- `schemas/classical-text-unit-inventory.schema.json`：单元定位记录 Schema。
- `prototype/classical_core16_text_unit_inventory.py`：从本地固定来源镜像重新生成索引；要求 Git blob SHA 与清单完全一致。

## 重新生成

本地来源镜像按仓库名目录组织，例如：

```text
SOURCE_ROOT/
  direct-phonology/ect-krp/jsonl/KR1a0001.jsonl
  chinese-poetry/chinese-poetry/论语/lunyu.json
```

运行：

```bash
python -m prototype.classical_core16_text_unit_inventory \
  --inventory data/classical_core16_batch_inventory_v1.jsonl \
  --source-root SOURCE_ROOT \
  --output-jsonl data/classical_core16_text_unit_inventory_v1.jsonl \
  --output-report data/classical_core16_text_unit_inventory_report_v1.json
```

## 必须保留的边界

1. 4 部有明确非四库来源描述，1 部仅有尚未解析的非四库谱系线索，6 部底本/来源仍未决；5 部明确四库本排除。来源分类统计见批量来源报告。
2. ECT-KRP 已删除标点、空白和旁注的文本，不得冒充外交式转录或逐字影印校本。
3. 《周易》每条上游记录暂按原生 text 字段定位，不把 69 条自动解释为 64 卦或十翼各层。
4. 《道德经》81 条也只按来源记录定位；其章次需和独立见证逐条确认。
5. 《诗经》保留诗题/篇类/分区/段落层次；不能把诗篇层次等同于毛序、毛传、郑笺已分离。
6. 《春秋》12 条源记录含经/传混合标记，整条保持 mixed 状态，后续必须按显式标记建立子范围。
7. decoded-field UTF-8 length 只表示解码后字段内容长度；没有计算序列化 blob 的 source byte offsets，不能与旧 span audit 混用。
8. 所有 2,880 条均为 text_layer=unclassified、Gold not_reviewed、training_eligible=false。

本索引让后续篇章/字节分层可以批量定位和复算，但不改变版本、影印、文本级授权或 Gold 准入状态。


## 《周易》固定 ECT-KRP 文件的结构候选

新增 69 条记录结构索引和 578 个 marker-delimited 区间，详见 [《周易》ECT-KRP 结构审计](./ZHOUYI_ECT_KR1A0001_STRUCTURE_V1.md)。这项工作仅覆盖固定的 ECT-KRP 数字文本候选，不替代独立版本校勘，也不代表《周易》四部丛刊等其他见证已对齐。
