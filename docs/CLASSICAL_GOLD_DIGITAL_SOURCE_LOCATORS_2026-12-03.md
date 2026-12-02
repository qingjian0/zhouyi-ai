# Classical candidate digital-source and leaf-locator audit — 2026-12-03

## Purpose and boundary

This note extends the existing M1 byte-integrity audit with reproducible upstream digital-source lineage and page/leaf locator evidence for the ECT-KRP-derived candidate claims. It does not authenticate a physical copy, inspect an original scan, validate the transcription diplomatically, produce M19 blind reviews/adjudication, create M2 Gold spans, grant rights, or admit Gold.

The upstream chain is pinned rather than relying on live branch heads:

- ECT-KRP repository: https://github.com/direct-phonology/ect-krp
- ECT-KRP commit: `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- Its `.gitmodules` at that commit pins the following Kanripo submodule commits.
- ECT-KRP README describes the corpus as preprocessed from Kanseki Repository texts, removing paratext (including commentary), punctuation, whitespace and non-Chinese characters, and declares CC BY-SA 4.0 for its texts. This is a cleaned computational transcription, not a diplomatic transcription or an independently authenticated scan.

## Pinned Kanripo submodules and actual file metadata

| Work | Kanripo repository | Pinned submodule commit | Readme/file metadata at that commit | Direct file |
|---|---|---|---|---|
| 荀子 | `kanripo/KR3a0002` | `1d41d9878c51d605ed67d8ae34fef40e956f329f` | Readme lists SBCK (四部叢刊) and WYG (文淵閣四庫全書). Volumes 15 and 16 declare `BASEEDITION=SBCK`, `WITNESS=SBCK`; volume 15/16 source filenames identify `SB03n0119-015/016`. | [卷十五](https://github.com/kanripo/KR3a0002/blob/1d41d9878c51d605ed67d8ae34fef40e956f329f/KR3a0002_015.txt), [卷十六](https://github.com/kanripo/KR3a0002/blob/1d41d9878c51d605ed67d8ae34fef40e956f329f/KR3a0002_016.txt) |
| 墨子 | `kanripo/KR3j0002` | `375d1c2b3cff0207f4d972e055ef329a57049b04` | Readme lists WYG (文淵閣四庫全書). Volumes 10 and 11 declare `BASEEDITION=WYG`; volume 10 begins with “欽定四庫全書”. The inspected volume headers do not provide a separate `WITNESS` field. | [卷十](https://github.com/kanripo/KR3j0002/blob/375d1c2b3cff0207f4d972e055ef329a57049b04/KR3j0002_010.txt), [卷十一](https://github.com/kanripo/KR3j0002/blob/375d1c2b3cff0207f4d972e055ef329a57049b04/KR3j0002_011.txt) |
| 呂氏春秋 | `kanripo/KR3j0009` | `74dcec0914faecae78b23ed32a2c4490747dd0c2` | Readme lists SBCK and WYG. Volume 13 declares `BASEEDITION=SBCK`, `WITNESS=SBCK`, `JUAN 13`, source file `SB03n0068-013呂氏春秋-卷第十三`. | [卷十三](https://github.com/kanripo/KR3j0009/blob/74dcec0914faecae78b23ed32a2c4490747dd0c2/KR3j0009_013.txt) |
| 管子 | `kanripo/KR3c0001` | `fcf471e11299ae5c14e89750375e0782e3676f46` | Readme lists SBCK and WYG. Volume 21 declares `BASEEDITION=SBCK`, `WITNESS=SBCK`, `JUAN 21`, source file `SB03n0115-021管子-卷第二十一`. | [卷二十一](https://github.com/kanripo/KR3c0001/blob/fcf471e11299ae5c14e89750375e0782e3676f46/KR3c0001_021.txt) |
| 莊子 | `kanripo/KR5c0126` | `abb9cd323dfd9520894b56b3b8ba2ec0ea50554f` | Chapter 2 file declares `BASEEDITION=CHANT`, `WITNESS=chant`, `ID H11-06-0033`. The meaning/expansion of CHANT and its exact underlying witness are unresolved; do not label it as a verified print edition. | [第二篇/卷二数字文件](https://github.com/kanripo/KR5c0126/blob/abb9cd323dfd9520894b56b3b8ba2ec0ea50554f/KR5c0126_002.txt) |

## Claim-to-upstream-record and leaf-locator crosswalk

The record identifiers below were matched against the pinned ECT-KRP JSONL files. The leaf markers were then located in the corresponding pinned Kanripo source files, not inferred from a title-level catalogue entry.

| Existing suggestion | Pinned ECT-KRP record | Kanripo edition declaration | Source locator |
|---|---|---|---|
| `xunzi-zhengming-tonglei-001` | `KR3a0002_016` | SBCK / SBCK; 荀子卷十六 | `KR3a0002_SBCK_016-4a` |
| Three Xunzi `zhengming-tuilei` suggestions sharing one exact 54-byte M1 quote span | `KR3a0002_016` | SBCK / SBCK; 荀子卷十六 | `KR3a0002_SBCK_016-10b` |
| `xunzi-jiebi-multidifference-001` | `KR3a0002_015` | SBCK / SBCK; 荀子卷十五 | `KR3a0002_SBCK_015-7a` |
| `xunzi-jiebi-xin-xuzhiyingjing-001` | `KR3a0002_015` | SBCK / SBCK; 荀子卷十五 | `KR3a0002_SBCK_015-8a` |
| `mozi-xiaoqu-tuilei-001` | `KR3j0002_011` | WYG; 墨子卷十一 | `KR3j0002_WYG_011-6b` |
| `mozi-xiaoqu-analogy-caution-001` | `KR3j0002_011` | WYG; 墨子卷十一 | `KR3j0002_WYG_011-7a` |
| `mojing-jingshuoshang-difference-001` | `KR3j0002_010` | WYG; 墨子卷十 | `KR3j0002_WYG_010-9a` |
| Both `lushi-chunqiu-yingtong` suggestions (one contained within the other) | `KR3j0009_013` | SBCK / SBCK; 呂氏春秋第十三卷 | `KR3j0009_SBCK_013-4b` |
| `guanzi-banfa-normative-analogy-001` | `KR3c0001_021` | SBCK / SBCK; 管子卷第二十一 | `KR3c0001_SBCK_021-2b` |
| `zhuangzi-qiwulun-category-001` | `KR5c0126_002` | CHANT / chant; chapter 2 file | `KR5c0126_CHANT_002-7a` |

The three Ten Wings suggestions come from the separate Gujilab Ten Wings M1 objects (Shuogua and Xici lower). They are **not** ECT-KRP records and have no equivalent Kanripo leaf locator in this crosswalk. Their existing M1 byte spans remain intact and must be connected to an identified source/version/leaf independently; do not copy the Wikisource transcription or infer a witness from the work title. One existing Xici suggestion begins with `易》` rather than a complete opening-bracket form; retain that anomaly for review rather than silently correcting its bytes.

## Integrity and duplication notes

- All 16 existing candidate quotes still independently resolve to exact immutable M1 UTF-8 byte spans and matching SHA-256 values (see `docs/CLASSICAL_GOLD_CANDIDATE_CLAIM_AUDIT_2026-12-03.md`).
- The three Xunzi interpretations share one exact quote/source locus. This is one evidence locus, not three independent textual observations.
- The two Lüshi Chunqiu suggestions overlap within the same passage and must be reviewed together.
- The 13 ECT-KRP suggestions resolve to five pinned upstream source families as follows: Xunzi, Mozi, Lüshi Chunqiu, Guanzi, Zhuangzi. The three Gujilab Ten Wings suggestions remain a separate sixth digital-source family only at dataset-aggregation level; the exact underlying witness lineage remains unresolved. None of this alone supplies three independent, rights-cleared source families for train/dev/locked-test.

## What is and is not established

Established:
1. Exact ECT-KRP source commit and exact submodule commit pins.
2. Digital edition labels and, where present, declared witness values from the pinned Kanripo volume headers.
3. Exact JSONL record IDs and page/leaf identifiers for the listed ECT-KRP candidate spans.
4. M1 byte integrity and candidate quote digests from the existing separate audit.

Not established:
1. Visual inspection of the underlying physical facsimile pages for these citations, or page image/checksum validation.
2. That metadata label `SBCK`, `WYG`, or `CHANT` by itself proves the actual physical exemplar, printing date, or a unique manuscript/edition identity.
3. Diplomatic transcription accuracy against the scan, textual variants, or full layer separation.
4. Independent M19 AI blind reviews/adjudication for these claim suggestions, M2 Gold spans, human-authorized purpose-specific rights receipts, G1/G2/G3 admission, or training eligibility.

ECT-KRP declares CC BY-SA 4.0; every use remains subject to its attribution/share-alike obligations and the repository's source-specific rights receipt gate. The Gujilab output CC0 declaration is not a blanket certification of every upstream transcription or witness. Rights review remains source-object- and purpose-specific.

## Current state

This is a stronger digital-source lineage and locator map, not Gold promotion. Formal Gold-admitted works remain **0** and training-eligible works remain **0**.
