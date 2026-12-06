# Core-16 批量来源记录索引 v1

## 本批结果

- Core-16 清单：16 部。
- 未被目录明确排除的候选：11 部，已索引 645 条上游记录；其中仅 4 部有明确非四库来源描述，1 部有尚未解析的非四库谱系线索，另 6 部底本/来源未决。
- 明确四库文渊阁本：5 部，未进入正文记录索引。
- 11 个来源文件均按 source map 中的精确 commit 获取，Git blob SHA 与完整性报告一致。
- ECT-KRP JSONL 使用行号定位；chinese-poetry JSON 使用 JSON Pointer。
- 只记录篇章/章节标识、文本字段路径、字符量和来源定位；不复制、不规范化、不改写原文。

## 文件

- `data/classical_core16_batch_inventory_v1.jsonl`：每条上游记录一个索引项。
- `data/classical_core16_batch_inventory_report_v1.json`：逐书统计、固定来源、排除清单、来源状态分类和准入状态。
- 逐文本单元定位见 `data/classical_core16_text_unit_inventory_v1.jsonl` 与 `data/classical_core16_text_unit_inventory_report_v1.json`；详见 `../docs/CLASSICAL_CORE16_TEXT_UNIT_INVENTORY_V1.md`。

## 重要边界

1. 《周易》《道德经》《大学》《中庸》《诗经》《尚书》《庄子》等仍有底本/见证未解决的问题；文件可解析不等于版本可用。
2. 只有《论语》《孟子》《礼记》《春秋》目前有明确非四库来源描述；仍需核验影印、文本层和数字文本权利。
3. 《春秋》记录含经/传混合标记；后续必须在原始记录内分层，不得整条当作纯经文。
4. 5 部四库本（墨子、荀子、韩非子、孙子兵法、淮南子）只保留排除记录，不采入正文索引。
5. 本批没有生成 Gold 或训练样本：Gold admitted = 0，training eligible = 0。

## 后续批处理

以记录索引为入口批量生成文本单元定位；目前已将 2,880 个单元逐一绑定到 JSON Pointer 或 JSONL 行字段。下一步再对高优先级篇章生成 UTF-8 byte-span；并行补齐非四库底本和文本级授权证据。精细分层不再以单本全书完成作为启动下一本的前置条件。


## 后续核心文本结构分层

《周易》ECT-KRP 固定文件的 64 卦条目、5 个十翼记录及显式标记拆分已单独登记；不要将该文件的记录结构直接套用到其他版本或见证。详见 `CLASSICAL_CORE16_TEXT_UNIT_INVENTORY_V1.md` 和 `ZHOUYI_ECT_KR1A0001_STRUCTURE_V1.md`。
