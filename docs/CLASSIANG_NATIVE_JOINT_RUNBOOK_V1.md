# 原生 Classiang 核心 Gold 联合训练运行手册 v1

> **定位：这是核心 Gold 的高置信度联合训练/正式评测路径，不是 Zhouyi-AI 的唯一训练入口，也不是主模型开工的前置条件。** 宽语料无监督预训练直接使用原生文本预训练入口；弱标注/AI 候选可进入独立标记的探索性结构训练。二者不等待本手册的 M19/M2 Gold 门禁。

## 目标与边界

本入口把已合并的原生 UTF-8 byte 语言模型、NativeStructureEncoder、联合梯度目标、M19/M1/M2 admission、双用途来源权利预检和 epoch runner 组装成一次可复现的 train → validation selection → checkpoint seal → isolated locked-test 流程。

它只接受已经完成 M19 独立审阅与仲裁、M2 Gold span 校验、M1 不可变字节验证，并且对语言模型训练和结构模型训练分别取得来源级授权的记录。**该限制只适用于本 Gold 联合训练入口**；上游候选、未审阅 claims、OCR 草稿和合成夹具仍可在对应的非 Gold 研究路径中使用，但必须保留其候选/弱标注/合成身份，不能冒充正式 Gold。

## 命令

从仓库根目录运行：

```bash
python -m pip install -e '.[model]'
python -m prototype.classiang_native_joint --help
python -m prototype.classiang_native_joint train \
  --graph artifacts/train-validation.graph.json \
  --test-graph artifacts/locked-test.graph.json \
  --train-labels artifacts/train-labels.jsonl \
  --validation-labels artifacts/validation-labels.jsonl \
  --test-labels artifacts/locked-test-labels.jsonl \
  --train-admission artifacts/train-admission.jsonl \
  --validation-admission artifacts/validation-admission.jsonl \
  --test-admission artifacts/locked-test-admission.jsonl \
  --m1-database artifacts/m1-evidence.sqlite3 \
  --train-rights-receipts artifacts/train-rights.jsonl \
  --validation-rights-receipts artifacts/validation-rights.jsonl \
  --test-rights-receipts artifacts/locked-test-rights.jsonl \
  --checkpoint artifacts/classiang-native-joint.pt \
  --report artifacts/classiang-native-joint-report.json \
  --epochs 50 \
  --batch-size 8 \
  --seed 17 \
  --patience 8 \
  --device auto
```

这里的 graph 文件必须遵循既有 native Gold artifact contract：`--graph` 是 train/validation 图工件，`--test-graph` 是独立 locked-test 图工件；二者的 manifest lineage 必须一致，但测试图不能与训练图别名。labels、admission 和 rights 文件分别按 split 存放，M1 SQLite 数据库是既有不可变 EvidenceRef 的唯一解析来源。

主要可调参数：

| 参数 | 默认值 | 说明 |
|---|---:|---|
| `--epochs` | 50 | 最大 epoch 数 |
| `--batch-size` | 8 | 训练批量，至少 2 |
| `--patience` | 8 | validation loss early stopping |
| `--d-model` | 128 | 原生 byte-LM 隐层维度 |
| `--layers` | 2 | 因果 GRU 层数 |
| `--slots` | 16 | 每位置类象槽数量 |
| `--structure-dimension` | 32 | 结构编码维度 |
| `--max-order` | 8 | 结构有序组合上限 |
| `--device` | cpu | 可选 cpu、cuda、auto |

## 实际执行顺序

1. 独立 preflight 校验 train、validation、locked-test 三个分区的 M19/M1/M2 admission、来源权利、source-family/group/document 隔离及图工件角色。
2. 训练进程只读取 train 与 validation 的 labels、M2 admission、M1 spans 和图数据。语言与结构两个用途的 rights preflight 必须绑定完全相同的三个 split 快照。
3. 结构图按 split 从原始图投影；模型词表只从 train 投影初始化。validation 只负责选取最佳 epoch 和 checkpoint。
4. 完成训练后保存最佳 validation checkpoint，包含两条模型分支、optimizer state、训练历史和 provenance digest，并计算 checkpoint SHA-256。
5. 新建独立 evaluator 子进程。该进程重新执行 preflight，确认所有输入摘要未变，然后才读取 locked-test labels/M2→M1 spans 并执行一次评估。
6. evaluator 以 exclusive-create 方式创建 checkpoint 摘要绑定的测试收据。已存在收据的同一 checkpoint/test 配对会被拒绝再次运行；中断后状态为 started 的收据也不会自动重试，以免无意重复查看 locked-test。
7. 最终 JSON 报告同时记录训练参数、输入工件摘要、validation 历史、locked-test 指标、checkpoint 摘要和独立评估收据路径。

## 数据最低条件

- train、validation、locked-test 每个分区至少有两个可用的独立样本；样本 ID、adjudicated group ID 和 source family 不能跨分区重叠。
- M19 必须是完成独立审阅与仲裁的可准入记录；M2 Gold spans 必须逐字节解析并匹配 M1 SHA-256。
- 来源权利回执必须分别允许 `native_language_model_training` 与 `native_structural_model_training`，且明确覆盖 M2 实际解析到的全部 M1 文档。
- 经文、不同见证本、不同版本与注文层必须保持独立 lineage。CC BY-SA、非商业许可、扫描件许可和转录许可按现有 rights gate 分开判定。
- 不存在真实 Gold 时，本命令会拒绝开始训练；工程 smoke 测试应继续使用单测中的合成对象，不要临时生成伪造 M19 reviewer、adjudicator 或 rights receipt。

## 产物

- Checkpoint：默认 `artifacts/classiang-native-joint.pt`。
- 总报告：默认 `artifacts/classiang-native-joint-report.json`。
- Locked-test 收据：自动生成在 checkpoint 同目录，文件名绑定 checkpoint SHA-256 前 16 位。
- 训练报告中的 `test_evaluation_count` 为 0；最终 run report 的 isolated locked-test evaluation count 为 1。模型参数选取只使用 validation。

## 恢复与重跑

`load_joint_checkpoint()` 可以恢复两条模型分支和 optimizer state。当前 one-shot CLI 不提供对已经完成 locked-test 的 run 继续训练，因为继续训练并重新评估同一 locked-test 会产生测试集泄漏。需要新训练轮次时，应使用新的 checkpoint 路径、明确的新数据快照和独立 locked-test 分区；不得删除旧收据来重复使用同一测试集。

## 科学验收

一次训练成功只证明工程路径可执行。真实类象能力仍需多随机种子、source-family/object-family/context-family holdout、组合 OOD、跨域迁移、反例修正、校准、拒绝质量、消融和预算匹配强基线。合成训练结果不能表述为已经理解《周易》或《道德经》。


## Unsupervised source-text pretraining admission

The provisional byte-LM pretraining lane is separate from semantic Gold admission, but it is not an unrestricted use of every text row in an open-license cohort. The consumer requires each train **and** dev record to carry **unsupervised_pretraining_permitted: true**, a non-empty **unsupervised_pretraining_review_id**, and four matching review bindings: **unsupervised_pretraining_review_source_text_sha256**, **unsupervised_pretraining_review_license_id**, **unsupervised_pretraining_review_source_uri**, and **unsupervised_pretraining_review_upstream_commit**. Those fields must exactly match the current row's text digest, license cohort, source URI, and pinned upstream revision. The trainer records admitted row counts and review references in its JSON training report.

These fields are intentionally distinct from **semantic_gold_admitted** and the general **training_eligible** field. A false Gold/general-training flag is not silently reinterpreted as permission for byte-LM training, and an open license declaration alone does not satisfy this project-specific use gate. No field is inferred or auto-filled by the trainer.

The source-text pretraining workflow first emits a pinned-manifest admission report. If any train/dev row lacks the explicit use-specific permission or review reference, or if its review metadata is not bound to the current text digest and source lineage, the report is **blocked_missing_use_specific_admission** and both fresh pretraining and legacy checkpoint re-evaluation are skipped. This is a project data-use control, not a legal opinion or a Gold review. Existing checkpoints produced before this gate remain historical artifacts; re-evaluation does not retroactively establish their admission status.
## CC0 source-text warm-start (native language pretraining → joint CPG-EI Gold)

The source-text pretraining checkpoint can initialize the language branch of the joint model. This is a parameter warm-start, not a promotion of source text into semantic Gold. The joint run must still pass its independent M19/M1/M2 and dual-purpose language/structure rights preflight.

For the current full source-text pretraining workflow, the CC0 checkpoint configuration is:

- `d_model=32`
- `layers=1`
- `slots=8`
- `max_seq_len=128`
- canonical vocabulary size 259
- parallel prediction horizon 4

The joint trainer requires an exact configuration match. Its defaults (128/2/16/512) therefore **must not** be used with this checkpoint. Supply the matching dimensions and both the checkpoint and its exact report sidecar:

```bash
python -m prototype.classiang_native_joint train \
  --graph artifacts/train-validation.graph.json \
  --test-graph artifacts/locked-test.graph.json \
  --train-labels artifacts/train-labels.jsonl \
  --validation-labels artifacts/validation-labels.jsonl \
  --test-labels artifacts/locked-test-labels.jsonl \
  --train-admission artifacts/train-admission.jsonl \
  --validation-admission artifacts/validation-admission.jsonl \
  --test-admission artifacts/locked-test-admission.jsonl \
  --m1-database artifacts/m1-evidence.sqlite3 \
  --train-rights-receipts artifacts/train-rights.jsonl \
  --validation-rights-receipts artifacts/validation-rights.jsonl \
  --test-rights-receipts artifacts/locked-test-rights.jsonl \
  --initial-language-checkpoint artifacts/classiang-source-text-pretrain-cc0-full.pt \
  --initial-language-report artifacts/classiang-source-text-pretrain-cc0-full-report.json \
  --d-model 32 --layers 1 --slots 8 --max-seq-len 128 \
  --checkpoint artifacts/classiang-native-joint.pt \
  --report artifacts/classiang-native-joint-report.json \
  --device auto
```

The filenames above refer to the isolated CC0 artifact produced by the pinned source-text workflow; verify the actual downloaded artifact names and report/checkpoint SHA-256 pairing before use. The CC-BY-SA checkpoint is deliberately rejected by this CC0 warm-start path. Keep it in its own licensed cohort and do not combine it into a CC0 joint checkpoint without a separately reviewed licensing and distribution design.

The joint trainer then updates the initialized language model together with the differentiable native structure encoder under the existing language, structure, and alignment losses. This is the intended route for testing whether unsupervised byte-language representations become useful to the CPG-EI structural branch. It is not evidence of semantic reasoning until the Gold admission and held-out capability evaluations are complete.


## 2026-12-06 exact-scope native byte-LM admission

The native source-text fast lane now consumes a derived train/dev-only package joined against the pinned M19 queue and the existing source-seed artifact. It does not infer permission from an open-license label alone. Current delegated project-use decisions authorize 409 exact Gujilab CC0 M19 records across 16 clean M1 documents, while 126 mixed Zhouyi/Shangshu records and ctext-derived records remain excluded. A separate ECT-KRP CC BY-SA 4.0 decision covers 221 exact M19 records across seven works, with attribution, license-link, modification notice and share-alike obligations preserved.

Exact comparison of text SHA-256, UTF-8 byte length, upstream URI/commit, M1 document ID and byte-span digest produces a **619-row train/dev-only subset**: 398 CC0 (386 train, 12 dev) and 221 CC BY-SA (201 train, 20 dev). One approved CC0 queue record assigned to locked-test is omitted using the manifest family assignment; the locked-test file is never opened or copied. Ten other approved queue records are absent from the pinned seed and are not synthesized. Every admitted row is bound to the exact source text and a per-work G1 internal source-use review record. The subset remains `semantic_gold_admitted=false` and `training_eligible=false`; this decision does not authenticate a witness or establish semantic Gold.


## 2026-12-06 controlled training-duration comparison

Both license cohorts were trained from the same exact 619-row admitted subset with the same 64-dimension, two-layer, 16-slot model, 128-byte stream chunks, EOS-boundary-masked parallel spans and parallel loss weight 0.25. Four epochs reduced dev next-byte perplexity but degraded five-prompt greedy diversity/repetition diagnostics:

| Cohort | 2-epoch PPL | 4-epoch PPL | 2-epoch unique-char ratio | 4-epoch unique-char ratio | 4-epoch trigram repeat |
|---|---:|---:|---:|---:|---:|
| CC0 | 41.87 | 14.79 | 67.99% | 36.26% | 46.51% |
| CC BY-SA 4.0 | 13.85 | 11.07 | 38.89% | 23.33% | 16.54% |

The CC0 pairwise common-span ratio rose from 0.617 to 0.879; the CC BY-SA ratio rose from 0.843 to 0.872, and distinct outputs fell from five to four. These are only five greedy prompts, not semantic benchmarks. Four epochs are **not promoted**: lower teacher-forced loss alone is insufficient evidence of better free-running language generation. Keep two epochs as the conservative baseline until larger-data experiments and semantic Gold evaluation are complete.

The parallel-span weight comparison also retains 0.25 as the current default. Weight 1.0 slightly improved parallel-span Top-1 (CC0 10.79% to 11.81%; CC BY-SA 15.36% to 16.36%) but worsened the primary next-byte PPL (CC0 41.87 to 42.66; CC BY-SA 13.85 to 14.24).

## 2026-12-06 expanded source-text train/dev scope

A second exact-scope package is being added alongside the original 619-row pilot. It preserves 25 Gujilab CC0 source families (9,666 train / 147 dev after excluding four ctext-derived rows and adding 12 already receipt-authorized Zhouyi spans plus the separate Shuogua and Xici-Lower G1 objects) and 45 ECT-KRP CC BY-SA 4.0 source families (561 train / 79 dev after excluding 296 NoPuzzle/Wikisource transcription rows). Total: 10,453 separately licensed train/dev rows. Every source-seed row is rechecked against the pinned candidate-manifest identity, upstream commit, URI, text digest and exact M1 byte span. The M1 SQLite evidence is opened immutable/read-only. Existing G1 receipt scopes are reused for the twelve Zhouyi spans and two Ten-Wings objects; all unlisted bytes remain excluded.

The source-seed ZIP is extracted through a fixed seven-member allowlist: candidate metadata, M1 evidence, seed manifest and train/dev files only. Locked-test members are never opened or extracted. The upstream acquisition workflow now publishes only those train/dev files, not locked-test files. CC0 and CC BY-SA remain isolated; ECT-KRP attribution, license link, modification notice and share-alike conditions are preserved. This is internal project-use admission only: semantic Gold and general training eligibility remain false, and public distribution is a separate review.
