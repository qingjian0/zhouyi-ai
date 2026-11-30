# 六部先秦古籍 AI 类象候选批次 v1

日期：2026-11-30  
状态：**30 条 AI 候选主张；六部作品；全部未审阅、非 Gold、无训练资格。**

## 复用范围

直接复用已固定并在 M1/M19 主线登记的 ECT-KRP 上游，不新建来源库、不复制整仓、不生成第二套 M19 队列。

- Repository: `direct-phonology/ect-krp`
- Pinned commit: `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- License: CC BY-SA 4.0
- 荀子：`jsonl/KR3a0002.jsonl`
- 庄子：`jsonl/KR5c0126.jsonl`
- 墨子：`jsonl/KR3j0002.jsonl`
- 韩非子：`jsonl/KR3c0005.jsonl`
- 管子：`jsonl/KR3c0001.jsonl`
- 吕氏春秋：`jsonl/KR3j0009.jsonl`

每个源文件 blob SHA-1、record ID、series ID 和所引用的完整上游 record 文本固定在 JSON 侧车中。每条候选保留精确引文、字符偏移、UTF-8 字节偏移、关系类型、解释范围与审查提示。

## 批次覆盖

| 作品 | 候选数 | 主要关系主题 |
|---|---:|---|
| 荀子 | 5 | 转化、工艺、经验观察、教化、工具借用 |
| 庄子 | 5 | 变化、尺度/承载、众窍差异、认识边界、视角修正 |
| 墨子 | 5 | 义的多元、病因类比、损害推理、人才激励、价值权衡 |
| 韩非子 | 5 | 制度条件、环境依赖、特征诊断、表象反转、依法治理 |
| 管子 | 5 | 物质条件、身国类比、水地类比、分类词汇、精气宇宙论 |
| 吕氏春秋 | 5 | 时令配属、审分、治身治国类比、强弱与风险、顺倒反转 |
| **合计** | **30** | 六个先秦来源家族 |

本批引用 24 条去重后的上游来源记录，不重复写入 M1，也不重建 M19 队列。

## 文本层次限制

- ECT-KRP 是清洗后的数字文本候选，不是外交式转录，不能替代具体刊本/见证核验。
- 荀子记录含杨倞注标题/注释痕迹；吕氏春秋记录含高诱训解、校正者等信息。两者已标记为层次待分，不得直接归入经文层 Gold。
- 管子篇章有复合文本层次，须逐篇来源核验。
- 解释提案只是 AI 假设，不能当作历史事实、哲学定论或自然科学规律。每条的 scope/caveat 必须随审阅保存。

## M19 复用

每条候选指向既有命名规则 `classical16:<work_id>:<source_record_id>`。这是复用既有队列的定位键，不表示候选已经通过 M19，也不增加新的审阅队列。

## 准入状态

30 条全部保持 source verification 未执行、M19 独立审阅 0、adjudication 0、M2 Gold spans 0、来源级权利回执不存在、split 未分配、`gold_admitted=false`、`training_eligible=false`。继续走现有 M1 → M2 → M19 → M62；禁止把 AI 候选直接写入训练 manifest。


## M19 queue membership audit (2026-11-30)

The original 16-work M19 queue artifact was retrieved from workflow run #4459 (artifact ID `15338166999`; archive SHA-256 `5fc053aaa20c60b8326c41eb2d308993d6968cbc5274e021f6f8c0b52ab0896c`). Exact `(work_id, source_record_id)` pairs were checked against its 756 source-unverified packets.

- 45 of the 141 AI candidates resolve to 39 distinct existing M19 case IDs: 15 Laozi candidates and 30 candidates across Xunzi, Zhuangzi, Mozi, Han Feizi, Guanzi and Lüshi Chunqiu.
- The other 96 candidates belong to 24 additional works outside the current 16-work queue. They are explicitly marked out-of-scope, not falsely marked as submitted or reviewed.
- All 756 M19 packets remain `source_unverified`; the 45 mapped candidates have zero independent reviews, adjudications and M2 Gold spans. Queue membership is not Gold admission.

Machine-readable join: `data/classical_ai_candidate_m19_membership_audit_v1.json`.
