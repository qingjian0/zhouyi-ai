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


## Pre-Qing-first witness candidates (research update 2026-11-29)

The current Gujilab candidate is not tied to an edition-level witness. The following independently catalogued witnesses should be used to establish and compare the transmitted text. They are witness candidates, not automatically cleared training sources.

### 1. BnF Pelliot chinois 2530 — Dunhuang manuscript fragment, juan 3

- Catalogue: [International Dunhuang Programme, Pelliot chinois 2530](https://idp.bl.uk/references/PelliotChinois_II/?page=2).
- The catalogue identifies a Wang Bi-commentary copy of *Zhou yi*, juan 3, from 噬嗑 through 离; the scroll has seven leaves of unequal length and 248 columns. The record describes red punctuation, annotations, corrections and variants against printed witnesses.
- A note beside the final title records a poem date in 660 CE. This note is not, by itself, proof that the manuscript was copied in 660; manuscript dating must be assessed independently.
- Scope is fragmentary. The large-text base layer and small-character commentary must be segmented separately. Use for passage-level collation only; no whole-work completeness claim.
- Rights and image-reuse terms: not reviewed; not training eligible.

### 2. BnF Pelliot chinois 2532 — Dunhuang manuscript fragment, juan 4

- Catalogue: [International Dunhuang Programme, Pelliot chinois 2532](https://idp.bl.uk/references/PelliotChinois_II/?page=2).
- The catalogue identifies a Wang Bi-commentary copy of *Zhou yi*, end of juan 4, covering 解 through 益; six leaves, 95 columns, with commentary in smaller double columns and recorded variants against printed witnesses.
- The catalogue entry supplies physical description and textual coverage but no firm copy date. Do not assign a Northern Zhou date without separate authoritative evidence.
- Scope is fragmentary and commentarially layered. Use for passage-level collation only; rights and image-reuse terms remain unreviewed; not training eligible.

### 3. National Library of China rare-book witness no. 00191 — Southern Song printed edition

- Publisher record: [National Library Press, 宋本周易（国家珍贵古籍丛刊）](https://www.nlcpress.com/ProductView.aspx?Id=12547).
- The publisher identifies the source as an early Southern Song woodblock edition held by the National Library of China and listed in the first batch of the National Rare Ancient Books Catalogue as no. 00191. The facsimile describes a nine-juan *Zhou yi* plus one juan of *Lüli* and records Wang Bi's notes, Han Kangbo's continuation and Lu Deming's phonetic glosses.
- This is a high-priority edition-level witness for page/leaf-based verification, but it is not a clean base-text-only object. Record the base text, notes, phonetic glosses, later annotations and colophons as separate textual layers. Confirm the complete contents and exact page/leaf locators from the physical facsimile before transcription.
- The publisher page is copyrighted; publisher/digital reproduction terms have not been cleared. Bibliographic identification does not grant model-training rights. Not training eligible pending rights review.

### 4. Existing 1922 Sibu Congkan facsimile — secondary collation witness

- Retain the already catalogued *Sibu Congkan* facsimile of the Shanghai Hanfenlou Song-print exemplar and its 2017 Commons scan as a secondary comparison witness. It is not the same object as the National Library no. 00191 copy. Its received text and Wang Bi/Han Kangbo/Xing Shu layers still require page-anchored separation.
- Keep the Gujilab JSON candidate, the Sibu Congkan scan, and the National Library no. 00191 facsimile as distinct source objects with separate hashes and locators.

## Additional secondary / supplementary witnesses

### 1. Kanripo KR1a0007 — Qing-era supplementary collation candidate

- Repository: [kanripo/KR1a0007](https://github.com/kanripo/KR1a0007)
- Catalog: [KR/KR1a.txt](https://github.com/kanripo/KR-Catalog/blob/master/KR/KR1a.txt)
- Catalog entry: `周易註疏-魏-王弼`, `四庫全書 文淵閣版, V7.6, p283`, 13 volumes, WYG.
- Contributors/layers: Wang Bi 注, Han Kangbo 注, Lu Deming 音義, Kong Yingda 疏; the text contains explicit `經` sections and page anchors such as `<pb:KR1a0007_...>`.
- The repository contains 45 text files. This is a much better collation witness than an unversioned text dump, but it is a commentary edition, not a clean base-text-only corpus. Under the project's pre-Qing-first research rule, this Qing-era Wenyuange print is supplementary gap-filling evidence only, not the primary witness.
- The Kanripo repository has no item-level LICENSE file. The [open-guji/book-text licensing guidance](https://github.com/open-guji/book-text) lists Kanripo non-CBETA material as CC BY-SA 4.0, but item-level permission and attribution still require confirmation. Do not ingest for model training yet.

### 2. Kanripo KR1a0001 — unresolved edition; secondary only

- Repository: [kanripo/KR1a0001](https://github.com/kanripo/KR1a0001)
- Catalog title: 周易（正文）; repository text is split into 69 files with page anchors.
- Its `BASEEDITION tls` identifier is not resolved to a bibliographic edition in the catalog, so it cannot independently establish edition provenance.
- Use only as a secondary collation witness until the edition and rights are resolved.

### Repeated 屯 title is not proof of identical duplicate text

The audit records the 屯 title in both `zhouyi#2` and `zhouyi#68`. The first occurrence is embedded in a merged 坤/屯 record; the second is a separate record. The audit does not claim the two payloads are byte-identical. Both must be preserved and compared against the page-anchored witness before any derived split or repair.
