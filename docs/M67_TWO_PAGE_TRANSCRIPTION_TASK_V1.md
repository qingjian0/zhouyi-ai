# M67 first-tranche page transcription tasks v1

Status: page-image derivatives for digital pages 9/10 are acquired and SHA-256 verified; **no transcription has been produced**.

## Selection

The first bounded tranche is digital DJVU pages 9 and 10 of:

- Underlying exemplar as catalogued: Shanghai Hanfenlou-held Song-printed 《周易》.
- Reproduction: 《四部丛刊初编》 facsimile (1922 reprint metadata is recorded in the source audit).
- Digital witness: `Sibu_Congkan0001-王弼-周易-2-1.djvu`, 146 pages, 2,591 × 4,217 px, 14,929,631 bytes, SHA-1 `fc08090cca7b480ca657a82c6697ce7cd1f055f0`.
- Wikimedia Commons file metadata marks the mechanical scan PD-scan / Public Domain Mark 1.0. This is a scan-object statement only.

The source page-number suffixes are digital page identifiers, not original printed folio numbers. Original leaf/juan locators and exact column boundaries remain to be mapped against the image.

## Remote page-image access check (2026-11-30)

The 1920px Wikimedia page-image derivatives for DJVU pages 9 and 10 were opened through their Wikisource page-image links and visually inspected at a preliminary layout level. Both image URLs are reachable and render the corresponding page images.

This check does **not** mean the image files were downloaded into the repository or hashed. No original printed folio number, zero-based DJVU page-index mapping, column-region polygon, or character-by-character diplomatic transcription was completed. The manifest records remote visual access while keeping image digest, folio mapping, column mapping, transcription, M1/M2 evidence and Gold fields unset.

## Separate layer tasks

The machine-readable manifest `data/m67/zhouyi_sibu_congkan_page_tasks_v1.json` contains four tasks:

| Digital page | Layer | Work |
|---|---|---|
| 9 | Received base-text candidate | Human must identify exact columns and transcribe diplomatically |
| 9 | Wang Bi commentary | Keep bracketed commentary separate from received 《文言》 |
| 10 | Received base-text candidate | Human must map exact continuation/column boundary |
| 10 | Wang Bi commentary | Keep explanatory text separate from received text |

Page 9 is especially important because the source audit identifies Wang Bi's commentarial passage beginning with the proposition that 易者象也. Do not conflate it with the separate received 《系辞下》 sentence or treat it as pre-Qin base text. The exact text itself is intentionally **not copied** into this task manifest.

## Data and rights guardrails

- No Wikisource CC BY-SA page transcription is copied into the project.
- No OCR is required or imported.
- Scan images are optional human witnesses, not model inputs.
- The scan's PD-scan/PDM metadata does not clear rights in a separately created or transcribed text object.
- The project-owned UTF-8 transcription and its own training-use rights must be reviewed separately.
- Every task currently has null transcription/hash, no M1 document or EvidenceRefs, no M2 spans, no reviewer/adjudicator identities, `source_status=unverified_transcription`, `gold_admitted=false`, and `training_eligible=false`.

## Handoff to existing pipeline

Once a human transcriber creates a project-owned diplomatic UTF-8 text for a task, and its edition/leaf/column/layer boundary is recorded:

1. Have two independent reviewers compare each character to the scan and register disagreements.
2. Use a separate adjudicator; never infer reviewer independence from software IDs alone.
3. Assess rights for the exact transcription object and intended use.
4. Ingest immutable UTF-8 bytes through the existing M1 store.
5. Create M2 byte-exact GoldUnitEvidenceSpan records and verify the immutable M1 spans.
6. Reuse M19 adjudication and M62 admission; split by source family/document lineage only after all gates pass.

This manifest is a task selector and provenance scaffold, not an alternative M19 or Gold store. Tests enforce that it cannot silently become Gold or training data.


## 2026-11-30 页图真实采集更新（CI artifact 复核）

在原任务登记之后，PR #658 的独立 GitHub Actions job 已从 Commons 成功下载第 9、10 页的 1920px 派生 JPEG，并上传 workflow artifact。Artifact 已从 GitHub 取回；本地解压后检查文件签名、尺寸并重新计算 SHA-256，结果与生成清单一致。

| Wikisource 数字页 | 项目文件名（artifact 内） | 大小 | SHA-256 |
|---|---|---:|---|
| 9 | `m67-sibu-congkan-djvu-page-9-1920px.jpg` | 1,054,342 bytes | `81971df166ab20ae54fabde0f40e0403b5b36ea72f7697a201607932bbba905c` |
| 10 | `m67-sibu-congkan-djvu-page-10-1920px.jpg` | 1,043,948 bytes | `69f7ea672af9d46aedb027cbe50f6e0f17fd212db48873f076346e1794d8891b` |

采集清单为 `data/m67/scan_page_acquisition_manifest_v1.json`；页面任务清单已回填上述摘要。Artifact run ID 为 `46525623239`，artifact ID 为 `15430260786`，压缩包 SHA-256 为 `8cc7b9c245dcbd76110317a214979adb445f0fd9f0392b478f9c433f84e79ac4`。页图目前保存在 Actions artifact（保留至 2026-12-30），并未把二进制图像加入 Git 历史；仓库记录的是可复核 URI、文件名、大小和摘要。

**边界未变：** 原始 DJVU 文件未落盘；数字页 URL 后缀尚未证明等于 DJVU 零基索引或原书叶码；列界映射、项目自有外交式转录、逐字人工复核、M1/M2、M19 审核及 Gold admission 均未完成。页面图像仍只作可选人工见证，不作为模型输入。
