# Xunzi M19 accepted exact-span candidates — 2026-12-04

All eight accepted Xunzi M19 records now have an exact quotation located inside an immutable M1 chunk. The offsets are absolute UTF-8 byte positions and were checked against the M1 SQLite artifact's chunk bytes and SHA-256 values.

Two records use the append-only corrected locators from the companion correction audit: `KR3a0002_005` and `KR3a0002_007`. The other six use their already-correct M1 chunk references.

Machine-readable candidate set: `data/classical_m19_xunzi_accepted_exact_span_candidates_2026-12-04.json`.

Each record binds its case, queue-task digest, original M19 packet digest, source-record digest, pinned upstream record ID, exact M1 EvidenceRef, exact quote, absolute and chunk-relative byte offsets, quote SHA-256, and Xunzi G1 rights receipt.

## Status boundary

These are **exact source-span candidates**, not formal `GoldUnitEvidenceSpan` records. The current M2 gold schema requires an adjudicated semantic-unit kind and canonical key. The imported M19 candidates deliberately remain `UNKNOWN` / `UNRESOLVED`; this audit does not invent those fields.

The source records match the pinned ECT-KRP digital source and M1 bytes. This does not authenticate a historical physical witness. Original M19 packets and review inputs remain unchanged. Formal Gold admitted = 0; training eligible = 0.
