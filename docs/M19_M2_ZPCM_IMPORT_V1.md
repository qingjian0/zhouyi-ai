# M19 to M2 ZPCM candidate import v1

Date: 2026-12-03

## Purpose

Persist completed M19 two-reviewer/adjudicator outputs into the M2 ZPCM candidate store without promoting them to Gold. This lets the project retain useful review work even when a later M19 batch is interrupted by provider billing or availability.

## Inputs and integrity checks

The owner-authorized import request pins:
- the merged acquisition run and PR;
- the exact CC0 and CC BY-SA M19 run IDs;
- the exact M19 request IDs for each license cohort.

The workflow verifies the run identity, branch, workflow path, repository, completed status and unexpired artifact. A failed M19 run is allowed only because its completed output rows are individually revalidated; a provider failure does not make incomplete rows valid.

The importer then:
1. verifies the exact M19 request snapshots and license-cohort separation;
2. checks the queue manifest bytes and each cohort JSONL digest;
3. reconstructs the complete queue task map and validates every M19 invocation journal record;
4. revalidates each completed output against its immutable queue row and reviewer/adjudicator journal entries;
5. recomputes packet and assessment digests;
6. recomputes the full M1 document manifest for each referenced document;
7. reconstructs every complete source record from immutable M1 chunk bytes and checks its absolute byte span and SHA-256;
8. verifies that the final adjudication cites only M1 references supplied for that queue record;
9. persists only `accept` and `conditional` outcomes into the append-only ZPCM M2 candidate scope, then reads back every candidate and receipt.

Abstain/reject outcomes are retained in a separate non-candidate sidecar and are not converted into negative training examples.

## Candidate representation

Each imported candidate has:
- stable record ID `classical-m19:<case_id>`;
- scope `classical-m19-candidates`;
- exact full M1 source record as its surface form;
- final M19 proposition as a typed attribute;
- all M1 chunk references as record context, and the adjudicator's selected M1 references on the proposition attribute;
- all reviewer/adjudicator invocation, prompt, input, output, queue, license and source lineage references.

The full source record is deliberately used as the surface form because the M19 packet has verified chunk-level references but does not itself admit a claim-level Gold quote span. The importer does not infer an exact claim span from a chunk reference.

## Non-promotion guarantees

Every imported record remains:
- kind: `UNKNOWN`;
- grounding: `UNRESOLVED`;
- epistemic status: `UNKNOWN`;
- truth status: `UNKNOWN`;
- canonical key: null.

The importer always reports:
- formal Gold spans admitted: 0;
- Gold admitted: 0;
- training eligible: 0;
- rights receipts: 0;
- physical witnesses verified: 0.

M1 byte integrity is not edition/witness authentication. M19 content acceptance is not source verification. CC0 or CC BY-SA metadata is not a substitute for a source-specific, purpose-specific rights receipt where one is required. Textual-layer holds, especially commentary/collation traces, remain in force.

## Current partial M19 batch

Pinned partial runs:
- CC0: run `47083048126`, request `20261203-cc0-batch-05`;
- CC BY-SA 4.0: run `47083066609`, request `20261203-cc-by-sa-batch-04`;
- acquisition: run `46673848238`, PR `#665`.

The two M19 artifacts currently contain 21 completed output rows (12 CC0 and 9 CC BY-SA), 92 valid invocation checkpoints, and 20 accept/conditional decisions. The remaining batch work stopped because DeepSeek returned HTTP 402 (insufficient API balance). The importer can persist the 20 completed candidates without making any model calls.

This is a cumulative snapshot import. Later M19 resume artifacts include previous completed rows and checkpoints; the importer can rebuild the M2 snapshot from the latest cumulative artifacts.
