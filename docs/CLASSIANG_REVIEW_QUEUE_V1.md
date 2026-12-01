# 类象主动候选队列 v1（探索阶段）

## 目的

将监督式文本跨度模型的未审阅候选转化为有来源、精确字符偏移、可复核的候选队列。该队列是**探索与候选发现工具**，不是 AI 审核器，也不是 Gold 准入器。

当前正式内容审核规则由 M19 AI 审核流程负责：两次相互盲审的 AI 调用、独立 AI 裁决、来源核验、M1/M2 精确证据以及独立来源权利授权缺一不可。

## 运行

先用已有的类象文本数据训练并保存检查点，再生成候选队列：

```bash
python -m prototype.classiang_learning DATASET.json \
  --checkpoint artifacts/classiang-text.json \
  --report artifacts/classiang-text-report.json

python -m prototype.classiang_review_queue DATASET.json \
  --checkpoint artifacts/classiang-text.json \
  --output artifacts/classiang-review-queue.json \
  --max-items 200 --max-per-domain 50 \
  --max-per-group 10 --max-per-observation 3
```

每个候选保留 observation、subject、domain、source、group、原文跨度、证据引用、模型建议、类别分数、熵、分数间隔和检查点摘要。选择按归一化熵降序、分数间隔升序，并对领域、来源组和 observation 设置上限。

## 审核与标签边界

- `pending_review` 是旧候选队列的状态标记，不表示内容已审核，也不要求真人标注。
- `suggested_annotation` 只是模型建议；不能直接写入 Gold、训练集或负例集。
- 需要进入 Gold 的候选必须升级为完整 M19 AI 审核包：两份盲审结果、独立 AI 裁决、模型/调用元数据和输入输出摘要。
- 只有 AI 裁决、来源/见证核验、M1/M2 字节证据、独立来源权利凭证和 split 隔离全部通过，才能进入 Gold 准入。
- 未审核候选始终是 unknown，不得自动转成负例。
- 旧 `TextRecord` / `append_reviewed_feedback` 协议只保留历史实验兼容性；它本身不是当前 M19 AI 审核凭证，也不能绕过 Gold v5。

## 分数解释

`normalized_entropy` 和 `score_margin` 只用于同一检查点下的相对排序。当前朴素贝叶斯 softmax 分数未经校准，不是正确率、真实性或因果置信度。队列不自动接受、拒绝或修订任何类象假设。

## 预算与复现

每条记录的候选跨度数量受 `max_candidates_per_record` 约束；超限记录会明确写入 `skipped_records`。输出包含模型 SHA-256、稳定 review item ID、队列 SHA-256、候选数、选择策略和跳过原因。相同数据、模型与参数产生确定性相同的队列。

## 验收边界

单元测试验证跨度来源、偏移、确定性、多样性预算与候选标签隔离。真正的类象能力仍须由来源明确、证据精确、AI M19 审核通过、权利授权有效、来源族隔离的真实多域 Gold 集验证。
