# 《老子》TLS 数字来源审计 v1

日期：2026-11-30  
状态：**TLS 代码已解析；TLS 数字整理层已固定；底本是复合来源，不是单一已认证刊本。**

## 核心结论

Kanripo \`BASEEDITION=tls\` 中的 \`tls\` 现已确认指向 **Thesaurus Linguae Sericae（TLS，汉学文典）**。海德堡大学的 TLS 项目页面说明，其 GitHub 数据由 \`tls-data\`（词汇/注释数据）和 \`tls-texts\`（原典文本）等包组成。

本次固定 TLS 文本仓库：

- Repository: https://github.com/tls-kr/tls-texts
- Commit: \`98f1486497029b79b6407294b7165b6e3851d52c\`
- 《老子》清单：\`Laozi.xml\`，blob SHA-1 \`f96d01e21bc8ad3569f28aad1781de24cc376561\`
- TLS 原典 TEI：\`data/tls/KR5c0057.xml\`，blob SHA-1 \`aa5476ca515aedae11f8de21a7a97c48e8cc1d07\`
- 来源说明表：\`meta/chant-refs.xml\`，blob SHA-1 \`133ead72fc01988ae4e1fb4b904b2bf27e0c9bb5\`

\`Laozi.xml\` 把 \`KR5c0057_tls\` 标为 TEI/XML、\`interpretative\`、\`role=base\` 的解释型数字层。它同时登记《道德真经》正文参照版本、帛书 A/B 见证候选、河上公注、王弼注和傅奕校定古本等不同层次。不能把这些层次当作同一个文本。

## TLS 自己对 KR5c0057 的来源说明

\`meta/chant-refs.xml\` 中 \`KR5c0057\` 的来源记录明确说明该条目由三个部分合并组成：

| 组成 | TLS 来源说明 |
|---|---|
| A | 正统《道藏》本王弼《注》本《老子》正文 |
| B | 《四部丛刊》影常熟瞿氏铁琴铜剑楼藏宋本河上公《注》本《老子》正文 |
| C | 河上公《注》 |

这项记录解释了为什么不能把 \`tls\` 简单等同于一个印本。中心 Kanripo 目录的 \`BASEEDITION=ZHW\` 与文本记录中的 \`BASEEDITION=tls\` 分别属于目录/数字层次；TLS 自身的来源说明又指出 A/B/C 复合结构。当前不应把 ZHW、TLS 与某一单一印本未经证明地强行画等号。

## 原典 TEI 的文本状态

\`data/tls/KR5c0057.xml\` 的 TEI header 记载：

- Source description：由 TLS textfiles 在 2019-03-20 转换为 Kanripo 格式。
- 文件记录规模：5,941 字符、1,328 个 segment。
- 记录了 2023-05-10 与 2023-07-06 两个编辑时间戳。
- 部分 segment 带 \`resp="#CH"\` 和 \`modified\` 属性，明确存在整理/编辑痕迹。

因此它适合作为可定位的数字整理来源和版本对照层，不应直接称为外交式转录，也不能替代项目自有的逐字核验文本。

## 许可记录

固定 TLS 仓库中存在不同范围的许可声明：

- \`LICENSE.md\` 声明 CC BY-SA 4.0；
- \`Readme.md\` 声明 CC BY 4.0；
- \`repo.xml\` 的 eXist 包元数据列 AGPL-3.0。

这些文件的适用对象/范围并未在本次审计中被逐路径完全厘清。项目继续对具体文本对象执行来源权利审查；本审计不把软件包许可证直接当作原典数据许可证。AI 候选侧车继续按上游 ECT-KRP 的 CC BY-SA 4.0 义务保留署名及相同方式共享。

## 对项目数据链的影响

- 解除 \`tls\` 缩写含义不明这一项；**没有**解除单一物理底本身份、页/叶定位和逐字核验要求。
- 现有 ECT-KRP 81 章文本仍为清洗候选，继续保留既有 M1/M19 映射，不重复建库。
- TLS 应作为单独数字整理/交叉校验来源登记，A、B、C 及帛书、河上公注、王弼注等层次不得混为一体。
- 新建 15 条 AI 类象候选仍只是候选；本审计不产生 M19 审阅、仲裁、M2 Gold span、权利回执、Gold admission 或训练资格。

## 准入状态

\`gold_admitted=false\`；\`training_eligible=false\`；M19 独立审阅 0、仲裁 0、M2 Gold spans 0、来源级训练权利回执 0。

下一步只有在选定 A/B/C 中某个明确文本层、锁定具体数字/印本见证、取得可定位页/叶信息并完成项目自有 UTF-8 转录与独立逐字复核之后，才进入既有 M1 → M2 → M19 → M62 及来源级 rights gate。


## ECT-KRP / Kanripo / TLS 81-chapter text comparison

The fixed ECT-KRP file and TLS TEI each contain 81 corresponding chapter records. After Unicode NFC normalization and removal of punctuation, whitespace and all non-Han characters:

- **80 of 81 chapters match exactly**.
- The only difference is chapter 39.
- ECT-KRP and the pinned Kanripo chapter file both read `其致之也`.
- TLS TEI reads `其致之（一）也` in segment `KR5c0057_tls_039-1a.10`. That segment is explicitly marked `resp="#CH"` and `modified="2024-01-04T21:57:55.606+09:00"`.

The parenthetic `一` is therefore recorded as a TLS editorial intervention/correction candidate, not a verified independent manuscript or printed witness reading. The project must not rewrite the ECT/Kanripo source text to add it. Preserve the TLS editorial layer separately until a physical witness and scholarly basis are verified.

Pinned objects:
- ECT-KRP commit `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`, blob `14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5`.
- Kanripo chapter 39 commit `8f585085ff4ef2580eeb0f4376a763a62bcc7a95`, blob `29853533d5e29df2c68ef392b74e33a3e0aa74d3`.
- TLS TEI commit `98f1486497029b79b6407294b7165b6e3851d52c`, blob `aa5476ca515aedae11f8de21a7a97c48e8cc1d07`.
