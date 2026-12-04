# 古籍数字来源、版本见证与校勘工作规程 v0.1

## 1. 目标

建立可审计的古籍来源链。数字平台是检索、比对和定位入口，不自动等同于权威底本。凡进入 Zhouyi-AI 类象语料的文本主张，必须能回溯到具体作品、版本、卷篇、章句或页叶；如无法确定，标为候选或待考，不得标成已校定。

## 2. 来源入口分层

### A. 原始影像与馆藏数字资源优先

- 国家图书馆“中华古籍资源库”：提供善本、普通古籍、甲骨、敦煌、碑帖等影像资源，可作为核对版式、字形、行款和藏印的入口。官方资源介绍说明其无需注册登录即可阅览部分全文影像，并支持多库检索。入口：[中华古籍数字资源库介绍](https://www.ihns.cas.cn/njgsz/zcbm/lytsg/zydh/sjkdh/zwdj/202302/t20230223_6682071.html)。
- 识典古籍：适合全文检索、图文对照、版本比对和OCR辅助；OCR/自动标点结果必须回看影像，不可直接当校勘结论。平台资源范围及功能说明：[识典古籍数据库介绍](https://library.suda.edu.cn/df/fd/c4858a712701/page.htm)。
- 大学图书馆/特藏平台：用于查找具体馆藏、善本影像、丛书本和校本。访问条件可能限校园网或馆内。

### B. 多版本文本检索和异文比对

- 中国哲学书电子化计划（CTP）：适合检索经史子集、查看平行文本和不同数字见证；页面列出的底本信息须逐条记录，不可把聚合页面误认为单一底本。
- 维基文库：适合开放文本检索、章节定位和初步交叉核对；需确认其所据版本、录入状态及校对质量。
- 识典古籍：适合辅助检索、OCR和图文对照；自动生成的标点、识别文本和释义均属于辅助结果。

### C. 目录与版本源流

- 《中国古籍书目数据库》、历代目录、馆藏目录、丛书目录、善本提要和序跋用于确认书名、作者题署、卷帙、刊刻、收藏和传承。
- 《四库全书总目》、四库存目及清代辑佚成果仅作目录学、版本学和补遗见证；不得用四库本作为先秦文本唯一原始见证。
- 类书、丛书、引书和辑佚本必须记录“引书/辑书—被引原书—当前见证”的转引链。

## 3. 每条文本记录的最低字段

1. 作品：书名、传统作者题署、成书年代范围、文类。
2. 见证：数据库/藏所、版本名称、刊刻/抄写年代、底本性质、影像链接。
3. 定位：卷、篇、章、段、页码/叶码、行次。
4. 文本状态：影像核对、转录未核、OCR未核、引文片段、意译/摘要。
5. 异文：不同见证的关键字句并列，不能先合并成“标准文本”。
6. 层级：经文/子书原文、古注、疏、辑佚、类书引文、现代整理、模型解释。
7. 权利：古籍原文、现代点校文本、数据库转录、影像各自权利状态分开记录。

## 4. 版本冲突处理

- 先保留原貌：异文并列，记录各见证，不在数据导入时擅自统一。
- 再评估：底本年代、传承关系、校勘记、引文年代、版本独立性。
- 后解释：某个异文如何影响类象判断，必须单独写出，不可把语义解释伪装成文字校勘。
- 无法裁定时：状态保持 disputed/underdetermined，不能通过模型投票强行确定。
- 后世注疏可作为解释史证据，不能回填为早期原文证据。

## 5. 清以前与清以后材料的边界

**清以前**：主体研究对象。按先秦、秦汉、魏晋南北朝、隋唐、宋元、明分层；作品自身存在层累、伪托、辑佚或作者争议时，单独标注，不因传统题署而消除争议。

**清代及以后**：只承担校勘、辑佚、版本流变、目录补漏、解释史和现代学术审查。若研究清代思想本身，才将清代文献作为主体。

## 6. 数据质量指标

- 引文逐字核对率；
- 影像可追溯率；
- 版本信息完整率；
- 异文记录率；
- 原文/注疏/辑佚/现代解释混淆率；
- 未经核验的 OCR 进入已校定语料的比例；
- 训练/测试按作品、版本和注疏谱系隔离的泄漏率。

项目的目标不是尽可能快地堆积古文，而是使每条类象主张可定位、可复核、可质疑、可撤回。


## 2026-12-04 operational decision: text-only source workflow

This dated decision supersedes the image-first discovery and image-recognition steps above for ongoing Zhouyi-AI corpus work. It does not rewrite historical provenance records or waive existing evidence, rights, or Gold-admission requirements.

- **Input scope:** use textual materials already present in Git repositories first: project-owned text files, structured corpus records, source catalogs, existing textual witnesses, and their commit history.
- **No image-recognition work:** do not run OCR, image-to-text extraction, scan segmentation, visual transcription, or image-based review for future corpus tasks. Existing scan artifacts and prior image-triage notes remain archival records only.
- **Text-source audit:** record repository URL, immutable commit/ref, file path, work/title, edition or witness when known, locator (juan/chapter/section/paragraph), exact source text, transcription/editorial status, and license/rights statement.
- **Reuse before acquisition:** search the current repository and relevant public Git repositories for an existing text before creating or importing a duplicate. Preserve source text and normalized text separately; retain variants rather than silently choosing one.
- **Quality boundary:** repository presence is not proof of textual correctness or permission. Unproofread, OCR-derived, unattributed, or rights-unclear text remains candidate/discovery material and cannot be promoted by convenience.
- **Gold boundary:** this workflow preference does not silently change M1/M2 or M62 validators. If a text-only witness cannot satisfy an existing Gold gate, keep it outside Gold and report the precise unmet gate; do not bypass the gate or claim admission.

### Existing in-repository text assets to reuse first

- `data/classical_xiang_corpus.v0.1.json`: existing claim-level classical-text corpus.
- `data/classical_yixiang_casebook.v0.1.json`: existing yixiang casebook.
- `data/classical_yixiang_source_catalog.json`: 148-entry candidate work/source catalog; candidate listing is not proof that source text is ingested.
- `docs/CLASSICAL_YIXIANG_CORPUS_AND_RESEARCH_PROTOCOL.md`: corpus scope, source-layer separation, and staged collection protocol.
- `docs/YIXIANG_M62_GOLD_ADMISSION_GATES_V0_1.md`: current Gold admission boundary and source-provenance requirements.

The next corpus pass must inventory these existing text records and search Git repositories for reusable full-text witnesses before considering any new acquisition.


## 2026-12-04 Git text-source reconnaissance

The following repositories were inspected as text-reuse candidates. These are source leads, not automatic Gold admissions.

| Repository | Pinned inspected ref | Existing text assets | Assessment |
|---|---|---|---|
| [NoPuzzle/zhiyi](https://github.com/NoPuzzle/zhiyi) | `9c88a30a2f625286fa8bae5127d16765199cf917` | `data/classical-text.json`, `data/classical-wings.json`; 64 hexagram judgments, 384 line statements, Tuan/Image/Wenyan and five transmitted treatises | **Best first comparison candidate.** Its source documentation records fixed Wikisource revision IDs/oldid URLs and CC BY-SA 4.0 transcription terms. It deliberately separates scripture from transmitted texts and excludes Wang Bi/Kong Yingda commentary from scripture fields. Its own `source-recorded` status explicitly does not claim a critical edition or full scan-based collation. Check attribution/share-alike compatibility before copying any content into this MIT-licensed repository. |
| [muyen/decoding-iching](https://github.com/muyen/decoding-iching) | `88d464be4fb0320687c10b849188fbb91493f1b5` | `data/ctext/zhouyi_64gua.json`, `data/commentaries/zhouyi_zhengyi_wikisource.txt`, `data/commentaries/zhouyi_jijie/zhouyi_jijie_complete.txt`, `data/commentaries/zhouyi_benyi/` | Useful broad text bundle, but repository license is CC BY-NC-SA 4.0 and its README says third-party assets have separate licenses. The inspected `周易正义` text begins with Qianlong imperial prefaces and is not a clean isolated early-text layer. Use only as a discovery/cross-check lead until each file's provenance and compatibility are resolved; do not bulk-import. |
| [open-guji/book-text](https://github.com/open-guji/book-text) | `791f7e4a98a5072b262880cdbc260b46e0c4a827` | Structured `Work/Book` text store with `manifest.json`, default text, alternate `wikisource/kanripo/collated` versions, fragments and source captures | Strong metadata architecture: manifests are designed to carry version/source/license/chapter metadata. The repository tree response was truncated during reconnaissance, so a specific Zhouyi full-text record and its manifest have **not yet been validated**. Search its index and manifests before reuse. |

### Findings in Zhouyi-AI itself

- The current source catalog already lists `zhouyi_jing`, `zhouyi_shiyi`, `wangbi_zhouyi_zhu`, `zhouyi_zhengyi`, and `zhouyi_jijie`, but all are marked `candidate_not_ingested`.
- `data/classical_xiang_corpus.v0.1.json` already contains located quotation fragments for 《系辞上传》《说卦传》《系辞下传》 and a distinct 《周易正义》 commentary record. The inspected records remain `candidate` / `unreviewed`, with unresolved base-edition and database-license fields.
- `data/classical_yixiang_casebook.v0.1.json` contains existing case material but does not replace full-text ingestion or source verification.

### Immediate reuse order

1. Audit the existing project claim fragments and source catalog against the fixed-revision text structure in `NoPuzzle/zhiyi`; reuse source metadata and text only where license terms are compatible and attribution can be preserved.
2. Locate the exact 《周易》 / 王弼注 text records and per-version manifests in `open-guji/book-text`; prefer a version whose manifest explicitly identifies its source and license.
3. Treat `muyen/decoding-iching` as a secondary comparison source unless its specific file-level license and edition lineage are independently cleared.
4. Keep all imported or compared material in discovery/review-pending until the existing M1/M2/M62 validators accept its source, rights, text-layer, locator, and adjudication evidence. No image recognition is part of this workflow.
