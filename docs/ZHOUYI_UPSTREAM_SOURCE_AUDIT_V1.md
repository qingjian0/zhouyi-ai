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
