# NoPuzzle/zhiyi Zhouyi text witness — source and license notice

## Status

- Classification: **candidate textual witness / discovery material only**.
- Gold admission: **false**.
- Training eligibility: **false**.
- M1: candidate-only, layer-separated evidence staging is implemented through the existing SQLite M1 ingestor; M2 spans and Gold admission are not performed by this import.
- Source authentication: **not independently completed**.
- Critical-edition status: **not claimed**.
- Image/OCR processing: **none**; only existing UTF-8 Git text assets were reused.

## Attribution

This source package reuses the classical-text transcription assets from **NoPuzzle/zhiyi**:

- Upstream repository: https://github.com/NoPuzzle/zhiyi
- Immutable upstream commit: `9c88a30a2f625286fa8bae5127d16765199cf917`
- Scripture file: [data/classical-text.json](https://github.com/NoPuzzle/zhiyi/blob/9c88a30a2f625286fa8bae5127d16765199cf917/data/classical-text.json)
- Transmitted-text file: [data/classical-wings.json](https://github.com/NoPuzzle/zhiyi/blob/9c88a30a2f625286fa8bae5127d16765199cf917/data/classical-wings.json)
- Upstream source documentation: [docs/classical-sources.md](https://github.com/NoPuzzle/zhiyi/blob/9c88a30a2f625286fa8bae5127d16765199cf917/docs/classical-sources.md)
- Transcription provider: Chinese Wikisource contributors; exact MediaWiki revision IDs and oldid URLs are retained inside each source record.

**Attribution:** NoPuzzle/zhiyi; Chinese Wikisource contributors for the underlying fixed-revision transcriptions. The source files retain their page-level attribution and fixed revision links.

## License scope

The upstream source documentation identifies the Wikisource transcription as **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)**:

https://creativecommons.org/licenses/by-sa/4.0/

This notice applies to the two copied source-data assets in this directory. It does not relicense Zhouyi-AI code or unrelated repository content. The repository's root MIT license must not be read as overriding the separate CC BY-SA 4.0 terms for these files.

The ancient underlying classical works are public-domain texts; that fact does not erase the attribution and ShareAlike conditions attached to the modern digital transcription.

## Pinned source integrity

| Asset | Upstream Git blob SHA | Scope |
|---|---|---|
| `classical-text.json` | `3e4d207f65d444d4b4cbf5ca86dedc3430d3ab6d` | 64 hexagram records; 64 fixed Wikisource revision URLs; 384 line-text entries |
| `classical-wings.json` | `e03f84205989972509e361f789509111345f46b2` | 64 hexagram records; 5 treatise entries; 69 unique fixed source-page revision IDs |

Upstream commit: `9c88a30a2f625286fa8bae5127d16765199cf917`.

## Textual-layer and quality boundaries

- The scripture asset identifies its edition as `《武英殿十三經注疏》本《周易正義》`.
- The transmitted-text asset keeps Tuan, Image, Wenyan and the five general treatises in a separate dataset; it must not be merged with later commentarial material.
- The upstream project labels these records `source-recorded`. Its source documentation explicitly says this is fixed-revision traceability, **not** a critical edition, completed cross-edition collation, or independent scan verification.
- Preserve the source's traditional characters, punctuation, record boundaries and extraction corrections. Any normalized derivative must be stored separately with reversible mapping.
- Do not silently treat this witness as identical to Gujilab, ECT-KRP, Wang Bi commentary, or any other textual witness.
- Before any M2/Gold or training use, separately resolve source-family identity, edition/witness sufficiency, exact text integrity, rights/training-use scope, blind review, adjudication and leakage-safe splits.

## Change record

The two JSON payloads remain unchanged as separate CC BY-SA 4.0 source assets. The project adapter extracts 12 field-separated UTF-8 candidate layers (296 layer-scoped records) and stages them as 12 immutable M1 candidate documents. Each record and field retains exact UTF-8 offsets and SHA-256 mappings to the project-owned candidate text; the source JSON Git blob identities are checked before ingestion. This is evidence staging only: it creates no M2 Gold spans, independent review, adjudication, training-rights receipt, Gold admission, or training eligibility. No text normalization, correction, OCR, or image processing is performed.
