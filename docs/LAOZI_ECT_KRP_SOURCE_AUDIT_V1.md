# 《老子》传世本候选来源审计 v1（2026-11-30）

## 结论

已直接核对固定版本 ECT-KRP 的 `KR5c0057.jsonl`：它包含连续的 81 章候选文本记录，记录 ID 为 `KR5c0057_001` 至 `KR5c0057_081`。这为《老子》传世文本提供了可复用的文本候选，不需要重新抓取同一份数据。

**审计结论仍是候选文本，不是已核验底本、外交式转录或 Gold。** 本次没有把上游文本提升为 M1/M2 精确见证、M19 审定或训练资格，也没有把马王堆、郭店异本或注释层混入通行本。

机器可读审计见 `data/laozi_ect_krp_source_audit_v1.json`。

## 固定来源与结构

- ECT-KRP 仓库：`direct-phonology/ect-krp`
- 固定提交：`b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- 文件：[ `jsonl/KR5c0057.jsonl` ](https://github.com/direct-phonology/ect-krp/blob/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f/jsonl/KR5c0057.jsonl)
- ECT-KRP 许可：[ `LICENSE` ](https://github.com/direct-phonology/ect-krp/blob/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f/LICENSE)
- Kanripo 来源：[仓库](https://github.com/kanripo/KR5c0057/tree/8f585085ff4ef2580eeb0f4376a763a62bcc7a95)、[ `Readme.org` ](https://github.com/kanripo/KR5c0057/blob/8f585085ff4ef2580eeb0f4376a763a62bcc7a95/Readme.org)
- Git blob SHA-1：`14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5`
- ECT-KRP 的 `LICENSE` 声明 CC BY-SA 4.0；使用和再分发须保留署名及相同方式共享义务。
- ECT-KRP README 说明其输出删除了旁注/注释、标点、空白和非汉字字符。因此这里的文本是清洗后的机器学习候选，不是逐字保留版式、标点和异文的外交式转录。

本次解析结果：

| 指标 | 结果 |
|---|---:|
| 记录数 | 81 |
| ID 范围 | `KR5c0057_001`–`KR5c0057_081` |
| 连续编号 | 是 |
| 重复 ID | 0 |
| 缺少必需字段 | 0 |
| 空文本记录 | 0 |
| 文本字符数（Unicode code points） | 5,572 |
| 单条最短 / 最长 | 25 / 143 字符 |

## 底本和版本边界

对应的 Kanripo 源仓库 `kanripo/KR5c0057` 固定提交为 `8f585085ff4ef2580eeb0f4376a763a62bcc7a95`。其 `Readme.org` 将主目录列为第一章至第八十一章，并另外列出一组 B 目录（条目编号 082–162，另有章节题名）。

对应的 [Kanripo 总目录条目](https://github.com/kanripo/KR-Catalog/blob/781711923e2ce6f82f6dacfb8576cd80774b7ec0/KR/KR5c.txt) 将来源描述为“《道藏》王弼《注》本《老子》正文”，但其 `BASEEDITION` 为 `ZHW`。这是额外的目录来源线索，不足以确定具体刊本、影印本或文字见证。

抽查主目录[第一章文件](https://github.com/kanripo/KR5c0057/blob/8f585085ff4ef2580eeb0f4376a763a62bcc7a95/KR5c0057_001.txt)，Git blob SHA-1 为 `aa680c932b78f4c29a94cb204bf43011afca887a`，其中记录：

- `BASEEDITION tls`
- `JUAN 0`
- 页面锚点 `KR5c0057_tls_001-1a`

`tls` 尚无可核验的书目解释；总目录的 `ZHW` 也没有在该条目中展开为具体刊本或印记。两个来源元数据代码存在不一致，不能自行推定二者等价。当前可确认的只有目录对底层来源的描述“《道藏》王弼注本《老子》正文”，具体版本/刻本仍待核。B 目录与主目录的书目关系、本次 ECT-KRP 81 条 JSONL 是否完整对应某个确定版本，均未由本审计证明。**B 目录必须保持独立，不得直接并入这 81 条候选。**


另有一份 [KR5 纯文本语料](https://github.com/tokushige-koyasan/kr5-corpus/tree/713afa8933c647018b3853ad1d08a4be45f19288)，其 `catalog.csv` 对 `KR5c0057` 明确记录：TLS 来源、现代标点 1,122 处、81 条 Org 章节标题，并说明目录版本栏 ZHW 与 master 正文底本 tls 不同。它与本次抽查的 Kanripo master 固定提交相同（`8f585085ff4ef2580eeb0f4376a763a62bcc7a95`）。

对 ECT-KRP 81 条 JSONL 与 KR5 纯文本 81 个章节逐章比较：去除页面标记、Org 章节标题，并从两侧去除非汉字字符后，**81/81 章字符序列完全一致，0 章不匹配**。因此 KR5 纯文本包是同一 Kanripo 主文本的另一种打包/标点处理，不是独立版本见证；不重复入库，不另建 source family。该比较只证明清洗后汉字序列一致，不证明底本本身已经核验，也不替代独立校勘。

## 新发现的河上公本扫描见证候选（2026-11-30）

已定位 TLS 来源注册表中组件 B 对应的具体扫描对象：

- 作品：汉题《老子道德经》，河上公章句；传统题署不等于作者/年代已定论。
- 底本著录：景常熟瞿氏铁琴铜剑楼藏宋刊本。
- 书目线索：[中国哲学书电子化计划《四部丛刊初编》第532册目录记录](https://ctext.org/library.pl?if=gb&remap=gb&res=77449)。
- 数字扫描：[Wikimedia Commons 文件页](https://commons.wikimedia.org/wiki/File:Sibu_Congkan0532-%E6%B2%B3%E4%B8%8A%E5%85%AC-%E8%80%81%E5%AD%90%E9%81%93%E5%BE%B7%E7%B6%93-1-1.djvu)；[Wikisource 索引页](https://zh.wikisource.org/wiki/Index:Sibu_Congkan0532-%E6%B2%B3%E4%B8%8A%E5%85%AC-%E8%80%81%E5%AD%90%E9%81%93%E5%BE%B7%E7%B6%93-1-1.djvu)。
- 文件规模：93 页，2,616 × 4,506 px，5,784,413 bytes；SHA-1 `703814a09aaf6174a4eb4dc509bfe6de70d91c70`；Commons 标记 PD-scan / Public Domain Mark 1.0。

### 解释边界

该扫描使 TLS 复合来源中已描述的 **B 组件**可以直接检查：四部丛刊影印的河上公本正文。它不是仅因“又找到一份扫描”就自动成为独立于 TLS/ECT-KRP 的第二个文本见证；必须先将其与 TLS 的 B 组件、ECT-KRP/KR5 master 做逐章对读，确认文字层、来源链和异文。

Wikisource 页面转录采用 CC BY-SA 4.0，不复制该转录作为项目训练文本。项目若使用该扫描，应基于页面图像独立转录，记录数字页索引、原书叶码、经/注文边界、图像摘要和逐字校勘；扫描件的 PD 标记不自动清除独立转录对象的权利问题。

当前只完成书目与扫描元数据定位；尚未抽样页图、映射原书叶码、生成项目自有转录、M1/M2 spans、M19 审阅或 Gold 准入。

## 河上公本页图抽样（数字页16，2026-11-30）

已打开并目视检查该扫描文件的 1920px 数字页16：[Wikisource 页16](https://zh.wikisource.org/wiki/Page:Sibu_Congkan0532-%E6%B2%B3%E4%B8%8A%E5%85%AC-%E8%80%81%E5%AD%90%E9%81%93%E5%BE%B7%E7%B6%93-1-1.djvu/16)。

可见版面包含“老子道经”“河上公章句第一”“体道第一”标题；经文以较大字号排印，河上公解释文字以较小字号排列。开篇“道可道、非常道、名可名、非常名”可在较大字号正文栏中辨认。这只证明扫描页可访问、版面层次可初步辨认，不等于完成逐字转录、原书叶码定位或整章校勘。

Wikisource 数字页15的页面转录报告有“建安虞氏刊于家塾”字样，可作为刊刻/牌记检索线索；该页图像尚未成功打开，因此暂不将此信息标为图像核实的版刻证据。页15与页16的数字页码都不是原书叶码。

本次没有把图像下载到项目仓库或计算 SHA-256，也没有复制 Wikisource CC BY-SA 页面转录。机器可读审计仅记录页16的远程图像抽样、未验证的牌记线索及尚未完成的叶码/转录工作。

## 与项目现有数据的关系

项目已将 `laozi` 设为唯一规范作品 ID；`道德经`、`老子道德经` 是标题别名，旧 machine ID `daodejing` 仅作兼容别名。现有复用映射指向同一固定文件，不应再创建第二份作品或重复 source family。

《老子》通行本的 81 条候选记录已经包含在项目既有 16 部古籍 M19 审阅队列中；队列生成器已将其文本字节与现有 M1 证据块核对。这一步复用既有 M1/M19，不另建队列。当前 81 项仍为 `source_unverified`，独立标注 0、仲裁 0，没有 M2 Gold 语义跨度。本审计不生成审阅者身份、页码、权利回执或语义标签。传世本、马王堆帛书乙本、郭店楚简、河上公注和王弼注必须分别维护来源、版本、文本字节和文字层。

## 下一步复用路径

1. 保留这 81 条为 `laozi` 传世本候选，不重复下载或复制一套语料。
2. 补核 TLS 的具体来源身份及目录代码 ZHW；两者目前只有来源线索，没有精确刊本信息。取得可定位的影印见证后，按具体版本和文本层逐章对读。
3. 将项目自有、可核验的 UTF-8 文本经现有 M1 摄取，再生成 M2 字节跨度；不要从清洗版反推缺失标点或异文。
4. 复用现有 M19 标注、独立审阅和仲裁，再执行 M62 与针对具体文本对象和模型用途的权利门禁。
5. 将整个 `laozi` source family 作为跨经典评估的独立留出单元，避免同源异本泄漏到训练集和 locked-test。

## 当前状态

- 新发现河上公本数字扫描：书目与扫描元数据已定位；页面图像抽样、原书叶码映射和独立转录仍未完成。该对象暂定为 TLS 复合来源 B 组件的可检查见证，不计作独立新 source family。

- 上游文本候选：已核对 81 条结构记录。
- 具体底本/版本核验：未完成（TLS 来源名称与 ZHW 目录版本代码尚未展开）。
- 同源加工语料交叉比对：81/81 章汉字序列一致，不视为独立见证。
- 外交式转录与逐字校勘：未完成。
- 两名独立审阅及仲裁：未完成。
- 正式 Gold-admitted works：0。
- Training-eligible works：0。

这项审计只缩小了《老子》来源查找和结构检查的工作量，不改变真实 Gold 的准入结论。
