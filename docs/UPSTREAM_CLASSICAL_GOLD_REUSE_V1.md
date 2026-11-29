# Upstream classical Gold candidate acquisition v1

This workflow reuses existing repositories and the project's existing M1/M2/M19/M62 evidence and Gold admission path. It does not create Gold labels and does not make upstream text training-eligible.

## Current coverage

The first tranche contains 16 work IDs (8 Gujilab candidates, 7 Cinaclassics rights-pending candidates, and 1 Ten Wings restricted candidate):

- **Gujilab structured JSON, CC0-declared:** 周易, 尚书, 诗经, 论语, 孟子, 礼记, 左传, 中庸.
- **Cinaclassics Markdown, rights pending:** 荀子, 马王堆帛书之老子乙本, 庄子, 墨子, 韩非子, 管子, 吕氏春秋.
- **License-restricted quarantine:** 周易十翼. muyen/decoding-iching supplies a standalone ten-key JSON file, but its repository license is CC BY-NC-SA 4.0 and its declared text source is gushiwen.cn. It is staged only in rights_pending; no M1 ingest or training use.

The Ten Wings JSON has ten separately keyed wings and declares gushiwen.cn as its source. Its README inventory says 8,676 characters while the JSON metadata says 23,239; this count discrepancy and the exact edition/witness must be resolved before admission.

The authoritative source catalog now contains all 16 first-tranche work IDs, including the canonical `laozi` work and `zhongyong`. The upstream `中庸` source is a single aggregate record (`zhongyong#1`), not a verified chapter-by-chapter transcription; its catalog entry remains a candidate and requires edition and locator review.

## Run

From the repository root:

```bash
python -m prototype.upstream_classical_corpus
```

The command downloads only the listed per-work files, pins upstream commits, records SHA-256 digests and writes under `.cache/upstream-classical-gold/`.

- Gujilab JSON records are staged as exact UTF-8 `content` strings and optionally ingested into the existing M1 SQLite evidence store at `.cache/upstream-classical-gold/m1-evidence.sqlite3`. Note: the pinned `中庸` file currently contains one aggregate record (`zhongyong#1`, `section=1`) with the whole work in its `content`; it does not supply verified chapter-level segmentation.
- Cinaclassics files are placed under `rights_pending/` byte-for-byte. The repository usage notice attributes the material to 殆知阁 but does not state an explicit data license. These files are **not** M1-ingested, training-eligible or Gold. The Ten Wings JSON is also quarantined under `rights_pending/` because its repository license is CC BY-NC-SA 4.0.
- The Ten Wings entry is downloaded from its standalone JSON source into rights_pending; it is not extracted from the mixed Gujilab Zhouyi file and is not M1-ingested because of CC BY-NC-SA 4.0.

To stage without writing M1:

```bash
python -m prototype.upstream_classical_corpus --skip-m1
```

Pull requests that modify this adapter or its source map also run `.github/workflows/upstream-classical-acquisition.yml`. That job downloads the pinned sources, performs the M1 candidate ingest, checks the 8/7/1 tranche boundaries, and uploads only the candidate manifest plus M1 database as a short-lived artifact. It deliberately does not upload the Cinaclassics rights-pending text files.

To stage a subset:

```bash
python -m prototype.upstream_classical_corpus --only shijing lunyu mengzi
```

## Admission boundary

All downloaded material remains an upstream candidate. A Gold record still requires, through the existing project workflow:

1. exact edition/witness and textual-layer identity;
2. rights review for the exact digital transcription;
3. immutable project-owned UTF-8 source text and M1 digest;
4. M2 byte-exact evidence spans;
5. independent text verification and independent annotation;
6. adjudication and source-family/document-disjoint split assignment.

Do not use the upstream proofreading state, source filename, CC0 declaration, or a generated instruction pair as a substitute for these gates. Do not merge base text with later commentaries. No source-catalog status is automatically promoted by this downloader.

## Upstream references

- [gujilab/chinese-classical-corpus](https://github.com/gujilab/chinese-classical-corpus)
- [cinagroup/cinaclassics](https://github.com/cinagroup/cinaclassics)
- [muyen/decoding-iching](https://github.com/muyen/decoding-iching) (Ten Wings candidate only; CC BY-NC-SA 4.0 quarantine)
- Pinned revisions and exact per-work paths: `data/upstream_classical_gold_reuse_v1.json`
