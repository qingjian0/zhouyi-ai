# Classical Xiang claims: batch AI pre-screen v1

Date: 2026-11-30  
Status: **AI triage complete; not Gold; not training-authorized.**

## Batch result

The existing `data/classical_xiang_corpus.v0.1.json` contains 43 candidate records and 52 draft claims. This sidecar screens every claim once against its supplied quotation and declared source layer.

| AI screen disposition | Count |
|---|---:|
| `pass_with_scope_caveat` | 8 |
| `pass_candidate` | 35 |
| `hold_source_witness` | 1 |
| `separate_commentary_layer` | 3 |
| `hold_context_gap` | 1 |
| `pass_with_decomposition` | 2 |
| `hold_evidence_gap` | 1 |
| `separate_modern_literature` | 1 |

The source dataset remains unchanged. This sidecar does not rewrite original claims, invent supports/counterevidence, or create M19 reviewer identities.

## Relaxed handling

- A straightforward claim that is internally consistent with its supplied quotation is retained as `pass_candidate`; this is a low-cost AI pre-screen, not a scholarly acceptance.
- Claims with explicit scope or segmentation concerns are retained with a caveat so they are not lost.
- Missing quoted support and secondary-witness cases are held rather than silently passed.
- Commentarial claims and modern scholarship are retained in their own layers, not mixed into primary classical text.

## What this does and does not establish

The screen only asks whether the supplied excerpt appears consistent with the draft claim. Each row also carries the exact witness identifier and locator, a UTF-8 SHA-256 of the unchanged quoted-text field, and a canonical-JSON SHA-256 of the original claim; the source dataset Git blob SHA-1 remains the immutable snapshot anchor. It does **not** authenticate the edition or witness, check the full chapter, establish the transcription, prove the interpretation, or establish rights to reuse the digital transcription/database.

No reviewer identities were invented. No M19 independent reviews or adjudications were created. No M2 byte-exact Gold spans or rights receipts were fabricated. Every entry explicitly remains `gold_admitted=false` and `training_eligible=false`.

## Remaining corpus-level gate

The separate 16-work M19 queue contains 756 byte-integrity-checked candidate packets, but all 756 remain `source_unverified`, with zero independent annotations and zero adjudications. The 81 Laozi records are included in that existing queue; the 4 M67 page/layer tasks still have no project-owned transcription. These 756 source packets cannot be batch-promoted from a manifest count alone: their source text and textual layer must be inspected and claims extracted against exact evidence.

## Next admissible acceleration

Use this sidecar to prioritize a fast human pass: first resolve the two hard holds, then confirm scope-caveated claims, while the source-specific transcription/rights/M2 steps are completed in parallel. Keep the three commentary claims and the modern-scholarship claim in separate corpora. A later promotion must create a new immutable version and satisfy the project's existing M19, M2 and v3 rights contracts.
