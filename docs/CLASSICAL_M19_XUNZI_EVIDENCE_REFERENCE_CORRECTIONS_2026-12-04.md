# M19 Xunzi evidence-reference correction audit — 2026-12-04

## Result

Two accepted Xunzi M19 adjudications cite the M1 chunk immediately before the chunk that actually contains the exact quotation. The source record and full M1 record reconstruction are intact; the defect is limited to the adjudication's chunk-level evidence locator.

The append-only correction artifact records the original and corrected references, immutable M19 packet and queue-task digests, exact quote byte offsets, corrected chunk digests, and exact quote SHA-256:

- `data/classical_m19_xunzi_evidence_reference_corrections_2026-12-04.json`

## Corrected cases

| Case | Original chunk | Correct chunk | Absolute quote bytes |
|---|---|---|---:|
| `KR3a0002_005` | `40955–49146` | `49146–57337` | `50112–50163` |
| `KR3a0002_007` | `65529–73721` | `73721–81912` | `76289–76403` |

Both corrected chunks belong to the same immutable Xunzi M1 document version, and their full chunk SHA-256 digests were checked against the M1 SQLite evidence database. The exact quotation byte ranges were sliced from the verified chunk bytes and independently SHA-256 hashed.

## Immutability and decision boundary

- The original M19 packet files, packet hashes, queue-task hashes, review inputs, reviewer outputs, and adjudicator outputs are not modified.
- This artifact is a supplemental locator correction, not a rewritten or backdated M19 review.
- The original `accept` decisions are preserved; the correction does not re-adjudicate content.
- Both cases remain `source_unverified` until the explicit digital-source re-assessment path is implemented.
- This correction does not create a `GoldUnitEvidenceSpan`, admit Gold, or make either case training-eligible.
- The Xunzi source retains its G1 CC BY-SA 4.0 AI rights receipt and corresponding attribution / ShareAlike conditions.
- No physical witness verification is claimed.

## Why this is separate

The M19 packet digest is a commitment to the original adjudication result. Silently editing its evidence references would invalidate the historical review chain. The correction is therefore append-only and binds to the exact packet and queue-task digests instead.
