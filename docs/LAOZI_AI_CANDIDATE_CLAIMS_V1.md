# Laozi AI-proposed class-image claim candidates v1

Date: 2026-11-30  
Status: **15 AI-generated claim candidates; not M19-reviewed, not Gold, not training-authorized.**

## Source and license

This sidecar reuses the already-pinned ECT-KRP received-text candidate for canonical work ID `laozi` (aliases: 《道德经》, 《老子道德经》):

- Repository: `direct-phonology/ect-krp`
- File: `jsonl/KR5c0057.jsonl`
- Commit: `b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f`
- Git blob SHA-1: `14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5`
- Declared license: **CC BY-SA 4.0**
- License: https://github.com/direct-phonology/ect-krp/blob/b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f/LICENSE

Attribution: Early Chinese Texts / Kanseki Repository (ECT-KRP), `jsonl/KR5c0057.jsonl`, pinned commit above, CC BY-SA 4.0. This derivative claim-candidate sidecar is itself marked CC BY-SA 4.0 in its machine-readable metadata, with the ECT-KRP attribution retained and the same share-alike obligation.

## Candidate coverage

The file contains 15 AI-proposed claims from 15 chapter records:

| Chapter | Candidate relation / concept |
|---:|---|
| 2 | Paired concepts and relational co-definition |
| 8 | Water as a functional/normative analogy |
| 11 | The functional role of empty space in artifacts |
| 14 | Boundaries of ordinary representation |
| 21 | Parallel use of 象、物、精 in a metaphysical description |
| 28 | Knowing one aspect while holding its counterpart |
| 40 | Reversal and weakness as descriptions of 道 |
| 42 | Generative sequence and yin-yang polarity |
| 51 | Distinct verbs for generation, nurture, formation and 勢 |
| 54 | Nested scales of observation |
| 58 | Reciprocal contingency between 禍 and 福 |
| 63 | Handling difficulty through early/small stages |
| 64 | Cumulative formation across three examples |
| 77 | Compensatory regulation in the 張弓 analogy |
| 78 | 柔弱/剛強 relation in the water argument |

Each entry includes the exact pinned source record text, an exact quote substring, code-point and UTF-8 byte offsets within that upstream record, a proposed relation label, scope limits and review caveats. It also points to the corresponding existing source-review task ID (`classical16:laozi:<record-id>`) from the 756-record queue. This is a pointer for reuse, not a claim submission or a second M19 queue. These offsets are **upstream-record offsets only**; they are not M1 EvidenceRefs or M2 Gold spans.

## TLS source-lineage cross-audit

The `tls` marker is resolved to the Thesaurus Linguae Sericae (TLS) digital text repository. Its pinned `Laozi.xml` marks `KR5c0057_tls` as an interpretative base layer, and `meta/chant-refs.xml` describes a three-part A/B/C composite (ZhengTong Daozang/Wang Bi base text, Sibu Congkan Song/Heshang Gong text, and Heshang Gong commentary). See `../data/laozi_tls_source_audit_v1.json` and `LAOZI_TLS_SOURCE_AUDIT_V1.md`. This clarifies the digital provenance, not a single physical printed witness.

## Textual and scholarly limits

- ECT-KRP documents its output as cleaned text with punctuation, whitespace, non-Chinese characters and paratext/commentary removed. It is not a diplomatic transcription.
- The Kanripo audit still has unresolved TLS/ZHW source metadata. The exact printed edition/witness is not authenticated.
- The alternative KR5 packaging matches the same Kanripo master; it is not an independent witness.
- The entries are AI interpretations of selected text fragments. They may be wrong, incomplete or overgeneralized. Every scope limit and caveat must be retained during review.
- The file is a claim-discovery aid, not a replacement for the existing M1/M2/M19/M62 or source-specific rights pipelines.

## Admission status

All 15 entries remain:

- `source_verification=not_performed`;
- not submitted to M19;
- zero independent M19 reviews and zero adjudications;
- zero M2 Gold spans;
- no source-specific training-rights receipt;
- split unassigned;
- `gold_admitted=false`;
- `training_eligible=false`.

The source is already present in the existing 16-work queue; do not create another Laozi work identity, M1 store, M19 queue or duplicate source family. These AI proposals are intended to help human reviewers locate potential class-image passages, not to bypass them.
