# E09 Verifier Runtime v1

Status: initial read-only process boundary implementation; not the complete #282 production deployment.

## Process and file boundary

- The Verifier runs under its own OS UID.
- It reads an immutable, Authority-published SQLite snapshot, never the live Authority database.
- The snapshot directory is owned by Authority, group-owned by a dedicated Verifier reader group, mode 0750; the snapshot file is mode 0440.
- SQLite opens the snapshot using URI `mode=ro` and enables `PRAGMA query_only=ON`.
- The Verifier UDS is owned by the Verifier process and exposes only `issue_verification_receipt@1`.
- Linux `SO_PEERCRED` UID mapping is server-side. Each UID receives an explicit scope allowlist; request JSON cannot assert an identity or expand scope.
- The Verifier uses its own receipt signer and pinned Authority signature verifier. Production private-key storage must be an HSM/KMS-backed signer.

## Snapshot publication contract

The snapshot must be a transactionally consistent copy produced by Authority's SQLite backup API after a committed event boundary. Publish by writing a temporary file, fsyncing it, validating its schema, setting the Authority owner / Verifier-reader group and 0440 mode, then atomically renaming it into place. Never copy a live WAL database file with ordinary filesystem copy.

The runtime intentionally does not implement snapshot publication or anti-rollback. A production composition root must provide a signed monotonic snapshot manifest (generation, database digest, event high-water marks) and reject stale generations before starting the Verifier. This is a remaining #282 acceptance gate.

## RPC

Request schema is closed and versioned by the operation name. The only operation in v1 is `issue_verification_receipt@1`; fields are `episode_id`, `authorization_ref`, `parent_state_ref`, `branch_ids`, `scope`, `learner_track`, and optional `candidate_evidence_refs`. Unknown fields fail closed. The transport applies bounded newline-delimited JSON frames and deadlines.

## Limitations

This increment establishes a distinct Verifier process entrypoint and a read-only SQLite snapshot boundary. It does not by itself prove the full Authority → Verifier → Writer deployment, automated snapshot freshness, KMS key rotation/revocation, or cross-process kill/restart recovery. Keep #282 open until those gates have end-to-end integration tests.

## Signed monotonic snapshot commit gate (v1 implementation)

The verifier runtime now requires both a signed manifest and an external checkpoint-store implementation. It validates the manifest before opening SQLite read-only:

- The snapshot is an immutable, generation-specific file named `e09-snapshot-g{generation}-{publication_id}.sqlite3`; a same-name generation is never overwritten.
- The closed v1 manifest binds the generation, publication ID, exact snapshot filename, byte size, SHA-256, DELETE journal mode, signed publication timestamp, signer issuer/key ID/key epoch, and a deterministic per-episode `MAX(sequence_no)` map.
- The signature covers canonical JSON for every manifest field except the signature itself. The configured signature-verifier callback must verify the Ed25519 signature and enforce the signer key ID/epoch policy, including key rotation and revocation. Key metadata is inside the signed message; a generic “signature is valid” callback that ignores key epoch is not a sufficient production trust policy.
- The external checkpoint binds both filenames and digests plus generation and event high-water marks. The verifier opens only the exact pair selected by `read_committed()`; missing/unavailable checkpoints, missing files, mismatches, and old signed generations fail closed. It never falls back to the newest file found in the directory.
- Each new generation must retain every previously committed episode and keep its maximum sequence number at or above the prior high-water mark. A generation counter cannot advance while silently dropping or rewinding event history; the external checkpoint CAS contract must enforce this together with the generation transition.
- The verifier requires snapshot and manifest to share one publication directory, authenticates the bounded manifest before asking SQLite to parse the snapshot, and only then checks snapshot digest, SQLite integrity and event high-water marks.
- Publication order is: write and fsync the immutable snapshot; write and fsync the immutable signed manifest; then advance the external checkpoint with compare-and-swap. A failed CAS leaves an uncommitted orphan pair and preserves the previously committed generation.

### Persistent checkpoint backend

`prototype.e09_snapshot_manifest.SQLiteSnapshotCheckpointStore` provides a file-backed implementation of the checkpoint CAS contract:

- A singleton checkpoint row is stored in a separate SQLite database using `journal_mode=DELETE` and `synchronous=FULL`; each transition uses `BEGIN IMMEDIATE` so independent publisher processes serialize through SQLite's write lock.
- The transaction compares the expected generation and enforces non-decreasing high-water marks for every previously committed episode before replacing the checkpoint row. The mark set is not allowed to drop an episode.
- Reopening the store after process restart returns the exact committed checkpoint. A `read_only=True` instance exposes the same committed value to a read-only Verifier process. New files default to mode `0600`; `0640` may be selected when deployment provisions a dedicated trusted reader group.
- The publisher and verifier reject a checkpoint database located inside the snapshot publication directory. Example: publisher uses `/var/lib/zhouyi-checkpoint/anchor.sqlite3` and verifier uses the same path in read-only mode; configure the directory and underlying volume outside the snapshot/manifest rollback domain, with ownership and group permissions provisioned by deployment.

This SQLite adapter provides durable local transactions and cross-process CAS, but **cannot protect itself if its own database or volume is rolled back**. Production anti-rollback still depends on the checkpoint path residing in independently managed durable storage (or an external monotonic service) with a restore policy separate from the Authority snapshot volume. The integration tests use a temporary second directory and do not certify a production storage topology.

The reusable implementation is in `prototype/e09_snapshot_manifest.py`:

- `publish_snapshot_manifest(...)` signs and durably publishes the manifest, then performs the checkpoint CAS.
- `SignedSnapshotManifestVerifier.verify(...)` checks the externally committed pair, exact bytes, signer callback, SQLite integrity, journal mode and episode high-water marks.
- `SnapshotCheckpointStore` is a protocol, not a local-file implementation. Production must supply a durable linearizable monotonic store that lives outside the snapshot/manifest rollback domain (for example, a separately administered KMS-backed or remote transactional store). A file stored beside the snapshots, timestamps, flock, or atomic rename is not an acceptable anti-rollback anchor.

The current unit tests use an in-memory checkpoint fake to verify ordering, tamper rejection, stale-generation rejection, signer rejection and CAS conflict handling. They validate the algorithm contract, not production checkpoint durability, independent-domain isolation, a real HSM/KMS key policy, or crash recovery across the deployment's external service. Those deployment acceptance gates remain open until a real backend and process-level fault-injection tests are supplied.

The runtime additionally takes a dedicated `snapshot_signature_verifier` callback, separate from the existing E09 authorization/receipt signature verifier. This prevents the snapshot publisher's key policy from being silently coupled to unrelated receipt trust. The callback receives the signed canonical manifest bytes; it must resolve the signed `signer_key_id` and `signer_key_epoch` against the deployment trust bundle and reject revoked or stale epochs.

For Authority-owned publication, `publish_signed_authority_snapshot(...)` composes the existing `SQLiteEvidenceSnapshotPublisher` with manifest signing and checkpoint CAS. It creates a fresh immutable generation path, leaves prior generations intact, and returns the exact committed snapshot and manifest paths. The lower-level publisher has an opt-in `replace_existing=False` mode backed by an exclusive filesystem link so concurrent publication cannot silently overwrite an immutable generation.

