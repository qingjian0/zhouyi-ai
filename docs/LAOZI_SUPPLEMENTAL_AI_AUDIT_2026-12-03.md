# Laozi candidate claims — supplemental AI audit (2026-12-03)

## Scope and verification

- 15 existing Laozi candidate claims across 15 unique M19 queue cases.
- All 15 quote spans independently matched to exact M1 SQLite source bytes.
- All 100 document manifests in the acquired M1 database recomputed successfully.
- This is a supplemental GPT-6 content audit, **not** a formal blind M19/G1 invocation, not an adjudication attestation, and not rights authorization.

## Decisions

| Candidate | Decision |
|---|---|
| laozi-ch02-relational-co-definition-ai-v1 | revise_claim |
| laozi-ch08-functional-analogy-ai-v1 | revise_evidence_span |
| laozi-ch11-function-from-absence-ai-v1 | revise_evidence_span |
| laozi-ch14-representation-boundary-ai-v1 | revise_evidence_span |
| laozi-ch21-layered-representation-ai-v1 | accept_with_scope |
| laozi-ch28-paired-aspect-retention-ai-v1 | accept_with_scope |
| laozi-ch40-dynamic-reversal-ai-v1 | revise_claim |
| laozi-ch42-generative-sequence-and-polarity-ai-v1 | accept_with_scope |
| laozi-ch51-multi-factor-formation-ai-v1 | accept_with_scope |
| laozi-ch54-nested-scale-observation-ai-v1 | accept_with_scope |
| laozi-ch58-reciprocal-contingency-ai-v1 | revise_evidence_span |
| laozi-ch63-scale-and-staged-intervention-ai-v1 | accept_with_scope |
| laozi-ch64-cumulative-formation-ai-v1 | accept_with_scope |
| laozi-ch77-compensatory-regulation-ai-v1 | revise_evidence_span |
| laozi-ch78-nonlinear-relation-candidate-ai-v1 | revise_evidence_span |

Totals: 7 accept with scope, 6 revise evidence span, 2 revise claim.

## Corrected M1 spans

| Candidate | Absolute M1 bytes | SHA-256 |
|---|---:|---|
| laozi-ch08-functional-analogy-ai-v1 | 1141–1279 | `5594dc567ff8afb165c6d6ac7b3db5ba037e4617b9401f1999e5c37fd6ac20fb` |
| laozi-ch11-function-from-absence-ai-v1 | 1606–1753 | `26d1b1df6a3a971d413ebd926f737298be7bfc77d90beaae98a7bc5e64055561` |
| laozi-ch14-representation-boundary-ai-v1 | 2323–2416 | `7bcddb45aa5d4a01d240fbb695f13a996066b01174b4c92ea5c7490c2718d5cc` |
| laozi-ch58-reciprocal-contingency-ai-v1 | 11760–11820 | `cee371ad20b7c7fd8bcedbeeb3d87a7a8336220fb1a7098efd7d9dbd6a8d42df` |
| laozi-ch77-compensatory-regulation-ai-v1 | 15805–15955 | `a08d2db9177f6d5cd7356358ecb3f76f5e40d088db00e75fe966799f397f72ad` |
| laozi-ch78-nonlinear-relation-candidate-ai-v1 | 16055–16268 | `d79d6d028d8685339d861c08871b77fc7ff0e4e80788eadebc91095df16c1dda` |

## Semantic corrections

- Chapter 2: retain the six distinct relational predicates; do not collapse 相生、相成、相较、相倾、相和、相随 into a single “mutual definition” relation.
- Chapter 40: keep “反” as the source's wording; do not pre-decide that it means modern “dynamic reversal”.
- Chapter 8: include “故几于道” and the subsequent parallel list.
- Chapter 11: include the closing “故有之以为利，无之以为用”.
- Chapter 14: restore the 夷、希、微 and 惚恍 context.
- Chapter 58: include “孰知其极，其无正也”.
- Chapter 77: retain the contrast between 天之道 and 人之道.
- Chapter 78: include the water analogy and the “知而莫能行” limitation.

## Gold boundary

Formal Gold admitted: **0**. Training eligible: **0**. The source is a cleaned ECT-KRP received-text candidate, not a diplomatic transcription, under the declared CC BY-SA 4.0 cohort. M1 byte checks prove source-object integrity, not witness authenticity. Formal admission still requires the source-specific, purpose-specific human-authorized rights receipt for `classiang_text_span_training`, formal blind AI review attestations at the selected tier, M2 GoldUnitEvidenceSpan records and leakage-safe dataset splits.
