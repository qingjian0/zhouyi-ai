# Core classical text policy: Zhouyi and Laozi

## Decision

《周易》 and 《道德经》 are first-class core source works in CPG-EI. Acquire and use existing machine-readable text directly. Image recognition and OCR are not prerequisites, and image-derived text is not part of the normal acquisition or training path.

If multiple textual witnesses or editions are available, retain and use each eligible text version independently. Do not silently collapse them into one normalized or synthetic "canonical" text.

## Identity model

Every retained text record must distinguish:

- `canonical_work_id`: stable work identity, `zhouyi` or `laozi`.
- `witness_id`: a stable identifier for the concrete edition, recension, manuscript, transcription, or digital witness.
- `source_family_id`: the independent textual-transmission/source family. Different witnesses must not be falsely represented as the same source merely because they share a canonical work.
- `source_revision` and `source_uri`: immutable upstream commit/revision and exact text location.
- `license_id`, attribution, share-alike and other reuse conditions.

The Zhouyi and Laozi canonical works must never be merged into one source family. Their witnesses remain separate from unrelated classical works. Distinct textual lineages remain distinguishable even when they are versions of the same canonical work.

## Text handling

- Prefer existing UTF-8, JSON, JSONL, XML, TEI, or other machine-readable text sources.
- Preserve the original witness text, script, punctuation, chapter/hexagram/line boundaries, source IDs, and version metadata.
- Keep diplomatic/source text immutable. Put normalized text, simplified/traditional conversion, collation, and editorial corrections in separate derived artifacts with reversible provenance.
- Record variants as parallel witness readings; do not overwrite one witness with another.
- A scan may be retained as optional bibliographic evidence, but OCR/image recognition is not a dependency for acquisition, dataset construction, or training.

## Training and evaluation

- Eligible text-only witnesses may enter unsupervised source-text pretraining without waiting for semantic Gold, provided their actual license and training-use conditions are satisfied.
- Keep license cohorts isolated where required. CC BY-SA materials retain attribution and share-alike obligations.
- Prevent version leakage: all witnesses of the same canonical work and any duplicated/derived copies must be assigned to the same train/dev/locked-test partition. Never place one edition in train and a near-identical edition of the same work in dev or locked test.
- Preserve a separate witness-level evaluation view so the model can be assessed on textual variation without treating legitimate variants as errors.
- Source-text pretraining is not semantic Gold, source authentication, or proof of CPG-EI reasoning capability. Gold and rights admission remain separately governed.

## Current repository evidence

- The pinned NoPuzzle/zhiyi 《周易正義》 text witness is already archived as UTF-8 source data under `data/external/cc-by-sa-4.0/nopuzzle-zhiyi/`; its adapter stages 12 separate textual layers and 296 candidate records into M1 without OCR.
- Its CC BY-SA 4.0 license, upstream commit, page revision IDs, and attribution are retained. It remains candidate evidence, not Gold and not yet training-eligible.
- The pinned ECT-KRP 《老子》81章 JSONL is now archived as a separate CC BY-SA 4.0 text asset at `data/external/cc-by-sa-4.0/ect-krp-laozi/KR5c0057.jsonl`; its upstream blob SHA, 81-record structure, cleaned-text limitations and attribution are recorded in its `SOURCE-NOTICE.md`. It is a candidate text asset, not a diplomatic transcription, Gold, or training-eligible corpus.
- Mawangdui Laozi A and B are registered as two separate discovered text witnesses, not as one merged Mawangdui version. Their Wikisource text entry points are known, but exact page revisions, column mappings and content digests are not yet pinned; they are not archived or training eligible.
- Guodian A/B/C character metadata and the TLS A/B/C composite remain discovery/audit records, not complete independent text assets. Do not count alternative packaging of the same Kanripo sequence as another witness.
- The machine-readable registry `data/core_classical_text_witness_registry_v1.json` is the current inventory of archived assets and unacquired candidates. It distinguishes work identity, witness identity, source family, text asset, license and admission status.
- Additional editions/manuscript witnesses should be added as separate immutable text assets when a machine-readable source and its provenance/license are verified. Do not invent a witness or infer its license from the age/public-domain status of the underlying work.

## Non-goals

This policy does not claim that any one digital transcription is a critical edition, that source authenticity has been independently established, or that every public-domain work's modern transcription is unrestricted. It does not authorize OCR as a substitute for source provenance or rights review.


## Current provisional source-text seed integration (2026-12-04)

- NoPuzzle/zhiyi《周易》 is now included through the existing M1 adapter: 12 preserved text layers and 296 records, kept under one source family and assigned to the train split.
- ECT-KRP《老子》's existing 81-chapter text cohort is reused; the newly archived repository copy is not added as a duplicate training copy.
- Latest seed artifact: CC0 9,983 records / 28 works; CC BY-SA 4.0 1,001 records / 51 works; total 10,984 records / 79 works. Splits are grouped by connected canonical-work and source-family identity.
- Both core works remain provisional source-text byte-LM inputs only. They are not semantic Gold and are not formally training-eligible. Smoke pretraining for the NoPuzzle《周易》 witness and ECT-KRP《老子》 cohort passed.
- Artifact source: upstream acquisition workflow run `47440017405`. Full-cohort one-epoch results are tracked separately by the native Classiang pretraining workflow.
