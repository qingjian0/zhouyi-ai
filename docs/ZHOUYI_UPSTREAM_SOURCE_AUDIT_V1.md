# Gujilab Zhouyi source quality audit v1

Pinned source: `gujilab/chinese-classical-corpus` / `output/wujing/zhouyi.json` at `09a6873e46760f20027e20bf48814f5c5cc05d66`.

Audit result: `requires_record_repair_and_witness_review`.

## Findings

- 69 JSON records contain 65 detected hexagram-title occurrences and 64 unique hexagrams.
- `zhouyi#2` declares 坤 but contains both 坤 and 屯.
- `zhouyi#68` contains 屯 again; the duplicate is preserved and not silently deleted.
- Five Ten-Wing chapters are separately keyed: 系辞上、系辞下、说卦、序卦、杂卦.
- The other five expected Ten-Wing layers (彖传上/下、象传上/下、文言) are embedded in the hexagram records, with 64 彖 markers, 442 象 markers and 2 文言 markers.
- No edition, edition ID, witness, witness ID, page locator, page, source URL or imprint fields are present in the records.
- All 64 canonical hexagram names are represented after normalizing the textual variant 遯 to 遁; this normalization is an audit alias only and does not rewrite source bytes.

## Decision

Keep this source in M1 as candidate evidence only. Do not promote it to Gold or train on it. Preserve the raw file and all 69 original record payloads. Any split/repair must create derived records with parent record IDs, exact byte spans, transformation code/version, source digests and independent human review.

The machine-readable snapshot is `data/zhouyi_upstream_source_quality_audit_v1.json`. The runtime acquisition adapter also emits `source_quality_audit` when staging `zhouyi_jing`.


## Independent witness candidates found

### 1. Kanripo KR1a0007 — preferred collation candidate

- Repository: [kanripo/KR1a0007](https://github.com/kanripo/KR1a0007)
- Catalog: [KR/KR1a.txt](https://github.com/kanripo/KR-Catalog/blob/master/KR/KR1a.txt)
- Catalog entry: `周易註疏-魏-王弼`, `四庫全書 文淵閣版, V7.6, p283`, 13 volumes, WYG.
- Contributors/layers: Wang Bi 注, Han Kangbo 注, Lu Deming 音義, Kong Yingda 疏; the text contains explicit `經` sections and page anchors such as `<pb:KR1a0007_...>`.
- The repository contains 45 text files. This is a much better collation witness than an unversioned text dump, but it is a commentary edition, not a clean base-text-only corpus. Under the project's pre-Qing-first research rule, this Qing-era Wenyuange print is supplementary gap-filling evidence only, not the primary witness.
- The Kanripo repository has no item-level LICENSE file. The [open-guji/book-text licensing guidance](https://github.com/open-guji/book-text) lists Kanripo non-CBETA material as CC BY-SA 4.0, but item-level permission and attribution still require confirmation. Do not ingest for model training yet.

### 2. Kanripo KR1a0001 — secondary witness

- Repository: [kanripo/KR1a0001](https://github.com/kanripo/KR1a0001)
- Catalog title: 周易（正文）; repository text is split into 69 files with page anchors.
- Its `BASEEDITION tls` identifier is not resolved to a bibliographic edition in the catalog, so it cannot independently establish edition provenance.
- Use only as a secondary collation witness until the edition and rights are resolved.

### Repeated 屯 title is not proof of identical duplicate text

The audit records the 屯 title in both `zhouyi#2` and `zhouyi#68`. The first occurrence is embedded in a merged 坤/屯 record; the second is a separate record. The audit does not claim the two payloads are byte-identical. Both must be preserved and compared against the page-anchored witness before any derived split or repair.
