# Gujilab Zhouyi byte-range rights correction — 2026-12-04

## Decision

The previous G1 receipt `ai-rights-g1-gujilab-zhouyi-jing-20261203` was document-wide even though the M1 document contains mixed-source material and the upstream README identifies ctext.org supplementation for selected records. That scope was too broad.

It is superseded by `ai-rights-g1-gujilab-zhouyi-jing-spans-20261204`, which authorizes **only 12 exact M1 record byte ranges** whose text SHA-256 values match the pinned Gujilab source records. All unlisted bytes are excluded, including ctext-supplemented records `zhouyi#68` and `zhouyi#69`.

Machine-readable audit: `data/classical_m19_zhouyi_span_scoped_rights_decision_2026-12-04.json`.

## Enforcement

- Rights receipts may optionally carry `authorized_spans`; absence means legacy document-wide scope, presence means fail-closed byte-range scope.
- M19 candidate import now checks every complete queue record against the receipt's exact byte range and SHA-256.
- Gold training-rights preflight checks every requested Gold evidence span is contained by an authorized range.
- A scoped receipt cannot pass verification without explicit requested ranges.
- The old receipt is superseded in the current receipt ledger; its historical content remains in Git history.

## Boundaries

This authorizes only the twelve verified Gujilab records for the listed training uses under the pinned CC0 declaration. It does not authorize any ctext-derived or otherwise unlisted content, does not authenticate a physical witness, and does not create Gold or training eligibility by itself.
