# 十二部古籍 AI 类象候选扩展批次 v1

日期：2026-11-30  
状态：**48 条 AI 候选主张；12 部作品；18 条去重来源记录；全部未审阅、非 Gold、无训练资格。**

## 来源复用

所有文本直接取自已经固定的 ECT-KRP 仓库，不创建第二个采集器或来源库：

- Repository: `direct-phonology/ect-krp`
- Commit: `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- Declared license: CC BY-SA 4.0

作品与文件：

| 作品 | 文件 |
|---|---|
| 周礼 | `jsonl/KR1d0002.jsonl` |
| 国语 | `jsonl/KR2e0001.jsonl` |
| 战国策 | `jsonl/KR2e0003.jsonl` |
| 淮南子 | `jsonl/KR3j0010.jsonl` |
| 论衡 | `jsonl/KR3j0080.jsonl` |
| 公孙龙子 | `jsonl/KR3j0007.jsonl` |
| 孙子 | `jsonl/KR3b0003.jsonl` |
| 山海经 | `jsonl/KR3l0090.jsonl` |
| 周髀算经 | `jsonl/KR3f0001.jsonl` |
| 逸周书 | `jsonl/KR2d0001.jsonl` |
| 说苑 | `jsonl/KR3a0007.jsonl` |
| 太玄经 | `jsonl/KR3g0001.jsonl` |

每条候选绑定上游 blob、record ID、精确引文、Unicode 字符偏移、UTF-8 字节偏移、解释范围和审查问题。

## 候选覆盖

- **周礼**：空间/官职分层、职能协调、行政尺度、军制等级。
- **国语**：力量克制与时机、德与兵、德性/财用/利害、多模态行为判断。
- **战国策**：赏罚公平、变法后的社会叙述、权力集中风险、地理资源论证。
- **淮南子**：天地圆方、阴阳化气、动物类象分类、物类感应。
- **论衡**：类比与证据相称、自然生成、劳作与结果偶然性、禀气混合。
- **公孙龙子**：白马非马、色形分维、复合指称条件、取譬论辩方法。
- **孙子**：战争风险、五事框架、信息示形、水与兵形类比。
- **山海经**：植物/异兽形态描述、相似物识别、神异功效文本层分离。
- **周髀算经**：圆方与比例、勾股几何、三四五关系、平方合成。
- **逸周书**：度量与补损、分次与和乐、好恶程度、成对胜负条件。
- **说苑**：识别微兆、早期干预、守法廉洁、本末与始终。
- **太玄经**：小利与大迷、中衢通达、白与泥淄、渐进改变。

## 文本层次和使用边界

- ECT-KRP 文本是清洗后的数字文本候选，不是外交式转录，也不自动确定具体刊本/见证。
- 战国策记录含鲍彪、吴师道校注痕迹；周髀算经记录包含甄鸾、李淳风等注释/重述；太玄经包含范望等解释与“测曰”层次。以上均标记为待分层，不可误并为未经校验的原始经文 Gold。
- 周礼郑氏注在不同记录层出现，需保持记录层差别。
- 山海经中的食用、佩戴功效是文本中的神异叙述，绝不转换为药效或现实事实。
- 公孙龙、孙子、周髀等作品的候选解释也都是 AI 假设，不是定论。

## M19 / Gold 状态

字段中只记录现有生成器的任务 ID 命名约定；`m19_queue_membership=not_verified_in_current_queue_snapshot`，不声称这些新候选已进入 756 条队列，也没有新增 M19 任务。

48 条候选全部保持：source verification 未执行、独立审阅 0、仲裁 0、M2 Gold spans 0、来源级权利回执不存在、split 未分配、`gold_admitted=false`、`training_eligible=false`。后续仅走项目现有 M1 → M2 → M19 → M62 路径，不得直接写入训练 manifest。


## M19 queue membership audit (2026-11-30)

The original 16-work M19 queue artifact was retrieved from workflow run #4459 (artifact ID `15338166999`; archive SHA-256 `5fc053aaa20c60b8326c41eb2d308993d6968cbc5274e021f6f8c0b52ab0896c`). Exact `(work_id, source_record_id)` pairs were checked against its 756 source-unverified packets.

- 45 of the 141 AI candidates resolve to 39 distinct existing M19 case IDs: 15 Laozi candidates and 30 candidates across Xunzi, Zhuangzi, Mozi, Han Feizi, Guanzi and Lüshi Chunqiu.
- The other 96 candidates belong to 24 additional works outside the current 16-work queue. They are explicitly marked out-of-scope, not falsely marked as submitted or reviewed.
- All 756 M19 packets remain `source_unverified`; the 45 mapped candidates have zero independent reviews, adjudications and M2 Gold spans. Queue membership is not Gold admission.

Machine-readable join: `data/classical_ai_candidate_m19_membership_audit_v1.json`.
