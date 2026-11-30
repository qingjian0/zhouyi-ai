# 第三批十二部古籍 AI 类象候选 v1

日期：2026-11-30  
状态：**48 条候选；12 部新增作品；18 条去重来源记录；全部非 Gold、非训练资格。**

## 来源复用

- Repository: `direct-phonology/ect-krp`
- Commit: `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- Declared license: CC BY-SA 4.0

| 作品 | 文件 | 文本层注意事项 |
|---|---|---|
| 潜夫论 | `jsonl/KR3a0010.jsonl` | 传世编纂文本候选 |
| 竹书纪年 | `jsonl/KR2b0001.jsonl` | 编年/神异叙事层次待校 |
| 春秋繁露 | `jsonl/KR1e0122.jsonl` | 传世文本候选 |
| 扬子法言 | `jsonl/KR3a0009.jsonl` | 李轨、柳宗元、宋咸、吴秘、司马光等注释层需分离 |
| 风俗通义 | `jsonl/KR3j0081.jsonl` | 名物训诂与所引故事来源需分层 |
| 商君书 | `jsonl/KR3c0004.jsonl` | 多篇编纂文本候选 |
| 列子 | `jsonl/KR5c0124.jsonl` | 张湛注与传世文本层次待分 |
| 新语 | `jsonl/KR3a0004.jsonl` | 传世文本候选 |
| 大戴礼记 | `jsonl/KR1d0076.jsonl` | 编纂/传注边界待核 |
| 释名 | `jsonl/KR1j0007.jsonl` | 训诂辞书层 |
| 晏子春秋 | `jsonl/KR2g0003.jsonl` | 历史对话编纂文本 |
| 吴越春秋 | `jsonl/KR2i0001.jsonl` | 历史/传说编纂叙事 |

每条候选保存完整被引用上游 record、源文件 blob SHA-1、精确引文、字符/UTF-8 字节偏移、关系提案、边界及审查提示。

## 主题覆盖

潜夫论（器用准备、学习修治、兼听、纳贤）；竹书纪年（天象祥瑞、五行德运、神异图书）；春秋繁露（文约法明、辞例随变、凶年权宜、礼信施报）；法言（磨砺、学思友磨、师为模范）；风俗通义（传言/图景失真、群体评价核验、微差误读）；商君书（因时变法、法与民、民政力量、刑力威德）；列子（生化、浑沦、清浊轻重、功能不全）；新语（来源不拘、因则、本末形影、近远）；大戴礼记（已然将然、礼法时间机制、君正民从、折冲）；释名（季节天名、阴阳训诂、寒暑感知比拟）；晏子春秋（社鼠猛狗、廉政如水、节欲中听、先修政再伐）；吴越春秋（五土与五谷、养与所养、季节农事、奢侈营建的劝谏）。

## 限制与准入

文本来自清洗后的数字候选，不是外交式转录。史书/神异材料不作事实证据；训诂、注释、编纂、寓言、政治修辞与自然观察必须保持不同文本层和主张类型。每条解释只是 AI 假设。

每条只记录现有生成器规则推导的任务 ID，`m19_queue_membership=not_verified_in_current_queue_snapshot`，不声称已进入现有队列。48 条均为 source verification 未执行、M19 独立审阅 0、仲裁 0、M2 Gold spans 0、权利回执不存在、split 未分配、Gold false、training false。不得把候选直接放入训练 manifest。


## M19 queue membership audit (2026-11-30)

The original 16-work M19 queue artifact was retrieved from workflow run #4459 (artifact ID `15338166999`; archive SHA-256 `5fc053aaa20c60b8326c41eb2d308993d6968cbc5274e021f6f8c0b52ab0896c`). Exact `(work_id, source_record_id)` pairs were checked against its 756 source-unverified packets.

- 45 of the 141 AI candidates resolve to 39 distinct existing M19 case IDs: 15 Laozi candidates and 30 candidates across Xunzi, Zhuangzi, Mozi, Han Feizi, Guanzi and Lüshi Chunqiu.
- The other 96 candidates belong to 24 additional works outside the current 16-work queue. They are explicitly marked out-of-scope, not falsely marked as submitted or reviewed.
- All 756 M19 packets remain `source_unverified`; the 45 mapped candidates have zero independent reviews, adjudications and M2 Gold spans. Queue membership is not Gold admission.

Machine-readable join: `data/classical_ai_candidate_m19_membership_audit_v1.json`.
