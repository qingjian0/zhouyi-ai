# M67 second-pass transcription candidate (GPT-6 / local OCR assist)

**Status: candidate only — not a blind independent-model review, not M1/M2, not Gold.**

## Provenance

- Repository: `qingjian0/zhouyi-ai`
- Source artifact: GitHub Actions artifact `15430260786` (acquisition run `46525623239`)
- Source manifest: `m67-scan-page-acquisition.json`
- Page 9 SHA-256: `81971df166ab20ae54fabde0f40e0403b5b36ea72f7697a201607932bbba905c`
- Page 10 SHA-256: `69f7ea672af9d46aedb027cbe50f6e0f17fd212db48873f076346e1794d8891b`
- Images: 1920 × 2721 JPEG each; hashes match the acquisition manifest.
- Processing: local Tesseract `chi_tra_vert` OCR plus GPT-6 visual inspection. No Gemini, no third-party model API, and no reuse of a Wikisource transcription.

## Visual findings

Both images are legible high-contrast scans with traditional Chinese text arranged in vertical columns, read right-to-left. Large-print main text and smaller commentary are interleaved on the same page. Font size alone is not a reliable layer classifier. The column boundaries and the position of each span must be retained before any text is admitted.

The acquisition manifest still records the leaf locator and zero-based DJVU page index as unverified. These must not be silently inferred from the URL suffix.

## Mechanical OCR candidate — page 9

```text
到 和 卸 i 生 一
就 燥 殼 猴 龍 風 從 虎 聖 人 作 而 萬 物 觀 本
手 天 者 親 上 本 插 他 者 親 下 則 各 從 其 其
全 和 文選
高 而 和 賢人 在 下 他 得主
不 才 之 勳 是 以 雷 而 有 傳 也 二 匡 隊 也 仍 辣 新生
邁 之 與 笑 乾 文 言 首 不 論 乾 而 先 說 元 下 乃 日 乾 何 也 夫 載 者
統 行 四 事 者 也 熙 子 以 自 強 不 息 行 此 四 者 才 首 不 論 乾 而 下
昕 吉 元 享用 角 餘 馮 皆 說 龍 至 於 九 三 總 以 君子 衛 目 全 去
易 考 衰 也 錠 之 所 年生 穴 義 出 有 其 王 拓 後 明之 以 其 寺 故 以
龍 握 乾 以 策 明 十 隨 其 廢 義 敝 到 象 融 是 故 初 九 九 二 龍 德 革 一
讓 苹 義 可 給 之 和 導電 協 必 袍 才 第
黃 間 而 之 各 其 其 坪 洛 苑 勿 用 下 也 見
竹 回 二 舍 也 估 日 草草 行 事 也 或 譯 吉光
```

## Mechanical OCR candidate — page 10

```text
自 試 也 尼龍 在 天 上 治 也 刻 龍 有 懊 翰 三
災 也 乾 元 用 九 天 下 治 出 轉 央
二 吃 站 二 各 瘡 相手 衣 畫
表
一 、 昌 ~
生 全 才 旋 各 打 得 昨 下 所 由 晴 層 所 文 生
少 疙 用 只 所 潛藏 見 苗
兀 沙 員 可 狐 . 和 厂 更 UM 一 二 (一 上 ~
田 天 下 文 明 終 日 電 畫 環 時 倍 行 歸 大 或
在 才 六 姥 歸 在 天 人 和 和
2 第 三 和 皆 和 力 時 運 許 】 元 用 九 用 胸
尤 龍 有 侮 與 時 伴 麻吉
天 則 才 迪克 廬 才 朮 者
可
滲 兩 亨 者 過 希志 者 人 除 丰 如 其 向 誠
```

## GPT-6 visual review notes

- The OCR output is noisy and must not be treated as a transcription.
- Page 9 visibly contains the Qian hexagram commentary sequence, including large-print passages associated with `潛龍勿用`, `見龍在田`, `終日乾乾`, `或躍在淵`, `飛龍在天`, and `亢龍有悔`; verify every glyph and exact column placement against the image before normalization.
- Page 10 continues the commentary and visibly includes `乾元用九，天下治也` in the large-print layer. The smaller commentary remains interleaved and needs separate span-level transcription.
- Do not fill damaged or clipped marginal text from a modern edition or from memory. Mark illegible spans as uncertain and preserve image coordinates.
- Do not infer a complete text layer from the partial OCR dump above.

## Gate status

| Gate | Result |
|---|---|
| Source artifact retrieval | Complete |
| SHA-256 verification | Complete |
| Visual scan inspection | Complete |
| Local OCR candidate | Complete; low reliability |
| Column map / span coordinates | Not complete |
| Diplomatic transcription | Not complete |
| Independent blind reviewer | Not supplied by this pass |
| Independent adjudication | Not complete |
| M1/M2 ingestion | Not performed |
| Gold admission | Not admitted |

## Required next action

Create a column-indexed span map for both pages (right-to-left column order; bounding boxes; main-text/commentary/paratext layer; glyph uncertainty), then perform a fresh visual transcription against the pinned images. Keep this candidate separate from any future genuinely independent model output.

## 2026-12-04 follow-up: coordinate extraction

The source ZIP was retrieved again and extracted locally. Tesseract `HanT_vert`, page segmentation mode 5, was run on both full-resolution JPEGs. TSV word boxes were grouped by horizontal center; this produces **OCR-detected x-clusters, not authoritative print-column boundaries**. Low-confidence or fragmented OCR clusters are retained rather than silently merged.

### Page 9 — OCR x-clusters (pixels, image width 1920)

| Cluster | Approx. x range | OCR boxes |
|---:|---:|---:|
| 1 | 236–306 | 15 |
| 2 | 359–396 | 2 |
| 3 | 428–446 | 6 |
| 4 | 540–581 | 22 |
| 5 | 830–850 | 23 |
| 6 | 904–930 | 22 |
| 7 | 988–1070 | 29 |
| 8 | 1078–1165 | 15 |
| 9 | 1240–1308 | 16 |
| 10 | 1382–1446 | 16 |
| 11 | 1686–1728 | 6 |

### Page 10 — OCR x-clusters (pixels, image width 1920)

| Cluster | Approx. x range | OCR boxes |
|---:|---:|---:|
| 1 | 200–278 | 10 |
| 2 | 300–375 | 7 |
| 3 | 416–468 | 4 |
| 4 | 496–496 | 1 |
| 5 | 550–578 | 7 |
| 6 | 634–726 | 17 |
| 7 | 744–816 | 10 |
| 8 | 836–886 | 12 |
| 9 | 902–902 | 1 |
| 10 | 956–1020 | 9 |
| 11 | 1036–1116 | 16 |
| 12 | 1128–1210 | 10 |
| 13 | 1224–1249 | 2 |
| 14 | 1286–1324 | 3 |
| 15 | 1359–1428 | 13 |
| 16 | 1438–1510 | 4 |

### Follow-up interpretation

- The OCR engine fragments some narrow columns into multiple x-clusters and misses others. These clusters are useful navigation hints only; they must not be used as final column IDs.
- Full-page visual inspection confirms the text block is bounded approximately by x=200–1760 on page 9 and x=150–1660 on page 10. The page 10 block is slightly skewed; any final bounding boxes should be polygon-aware or normalized against the local column baselines.
- Large-print main-text spans and smaller commentary are interleaved. The OCR output is insufficient to reliably classify all spans. A human-readable column map with exact layer labels remains outstanding.
- The fresh OCR output also confirms recognizable large-print anchors such as `在田時舍也終日乾乾潛龍勿用` (page 9, visual column sequence) and `乾元用九天下治也` (page 10), but these are anchor readings only, not a complete diplomatic transcription.

### Updated status

| Gate | Result |
|---|---|
| Source artifact retrieval and hash check | Complete |
| Second OCR pass on both pages | Complete |
| OCR word-box coordinate extraction | Complete; navigation hints only |
| Authoritative column segmentation | Not complete |
| Span-level main text/commentary classification | Not complete |
| Diplomatic transcription | Not complete |
| Independent reviewer / adjudication | Not complete |
| M1/M2 and Gold | Not admitted |


## 2026-12-04 disposition: archived under text-only workflow

The repository owner has changed the ongoing corpus workflow to **Git-first, text-only**. This scan/OCR candidate is retained solely as a historical record of work already performed.

- No further OCR, image inspection, scan segmentation, visual transcription, or image-based review will be performed for this tranche or future corpus collection under the current instruction.
- Page 9/10 scan work is stopped; the candidate is not a transcription and remains outside M1/M2 and Gold.
- The next work item is to locate and audit existing textual witnesses in Git repositories, starting with the project's existing corpus, casebook, source catalog, and any already-available Zhouyi/Wang Bi text files.
- This disposition does not waive source, license, version, transcription-quality, or M62 Gold gates. If an existing text cannot meet a gate without image review, it remains non-Gold; no gate is silently bypassed.

The image/OCR details above are preserved as historical provenance only and must not be treated as an active instruction to continue image processing.
