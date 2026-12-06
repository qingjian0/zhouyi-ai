# 《周易》ECT-KRP KR1a0001 固定文本结构候选

## 固定来源

- Repository: `direct-phonology/ect-krp`
- Commit: `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- Path: `jsonl/KR1a0001.jsonl`
- Git blob SHA-1: `f21bd5ab1edadc61ab4a9eb1c6b2953c99e1bece`
- 结构检查：69 条 JSONL 记录全部可解析，固定 blob SHA 匹配。

## 记录结构发现

- 前 64 条按连续 Unicode 易卦符号序列与上下卦标记，识别为 64 条卦条目候选；64 个符号唯一。
- 后 5 条按篇首文本签名识别为《系辞上传》《系辞下传》《说卦传》《序卦传》《杂卦传》候选。
- 64 条卦条目中，显式标记计数为：`彖曰` 64 次、`象曰` 443 次、`文言曰` 2 次。
- 依据这些标记生成 573 个卦条目内部区间，加 5 个完整十翼篇章候选区间，总计 **578 个区间**。

## 检出的源文本异常

第 18、29、39 条在预期卦符之前分别出现额外的符号和全角右括号：
- 第 18 条：前置 `䷎）`，其后为序列预期符号 `䷑`。
- 第 29 条：前置 `䷇）`，其后为序列预期符号 `䷜`。
- 第 39 条：前置 `䷎）`，其后为序列预期符号 `䷦`。

这些内容保留在上游来源中。本项目只登记异常和预期符号在解码字段中的位置，不删除前置字符、不修改原文，也不推测它们产生的原因。

## 偏移语义

所有分段偏移都是相对于每条 JSONL 记录中解码后的 `text` 字段：
- `decoded_field_codepoint_start/end`：Unicode code point 半开区间。
- `decoded_field_utf8_byte_start/end`：该解码字段重新编码为 UTF-8 后的半开字节区间。
- `source_file_byte_offsets=null`：没有把这些字段内偏移冒充为序列化 JSONL 文件中的字节偏移。

每条记录的区间首尾相接、无重叠并覆盖整个解码字段。没有复制文本内容到分段索引。

## 文件

- `data/zhouyi_ect_source_record_structure_v1.jsonl`
- `data/zhouyi_ect_explicit_marker_segments_v1.jsonl`
- `data/zhouyi_ect_marker_segmentation_report_v1.json`
- `prototype/zhouyi_ect_record_segmenter.py`
- `schemas/zhouyi-ect-record-structure.schema.json`
- `schemas/zhouyi-ect-marker-segment.schema.json`
- `tests/test_zhouyi_ect_marker_segmentation.py`

## 限制

这是一个固定数字转录文件的结构候选层，不等同于底本影印逐叶核验。标记“彖曰 / 象曰 / 文言曰”支持候选边界，但不自动完成注家归属、版本校勘、权利核验或 Gold 审核。其余 11 部核心来源不能直接套用相同分层规则。
