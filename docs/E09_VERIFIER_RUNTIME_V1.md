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
- A barrier-based integration test starts two independent OS Python processes against the same checkpoint file and releases them to CAS the same generation simultaneously; exactly one process may commit, and the losing process must observe a stale generation.
- Reopening the store after process restart returns the exact committed checkpoint. A `read_only=True` instance exposes the same committed value to a read-only Verifier process. New files default to mode `0600`; `0640` may be selected when deployment provisions a dedicated trusted reader group.
- The publisher and verifier reject a checkpoint database located inside the snapshot publication directory. Example: publisher uses `/var/lib/zhouyi-checkpoint/anchor.sqlite3` and verifier uses the same path in read-only mode; configure the directory and underlying volume outside the snapshot/manifest rollback domain, with ownership and group permissions provisioned by deployment.

This SQLite adapter provides durable local transactions and cross-process CAS, but **cannot protect itself if its own database or volume is rolled back**. Production anti-rollback still depends on the checkpoint path residing in independently managed durable storage (or an external monotonic service) with a restore policy separate from the Authority snapshot volume. The integration tests use a temporary second directory and do not certify a production storage topology.

The reusable implementation is in `prototype/e09_snapshot_manifest.py`:

- `publish_snapshot_manifest(...)` signs and durably publishes the manifest, then performs the checkpoint CAS.
- `publish_signed_authority_snapshot(...)` composes the existing SQLite online-backup publisher with immutable snapshot naming, signed manifest publication and the checkpoint CAS.
- `SQLiteSnapshotCheckpointStore` is a concrete file-backed local transactional implementation of `SnapshotCheckpointStore`. It uses `BEGIN IMMEDIATE`, `synchronous=FULL`, generation CAS and per-episode monotonic high-water enforcement. It supports a read-only Verifier instance and refuses storage inside the snapshot publication directory.
- `SnapshotCheckpointStore` remains the implementation protocol. The SQLite adapter provides local durability and cross-process serialization, but production must place its database on a separately managed volume/restore domain or use an external monotonic transactional service. A checkpoint file in the same rollback domain as the snapshots is not an anti-rollback anchor.
- `SignedSnapshotManifestVerifier.verify(...)` checks the exact checkpoint-selected pair, exact bytes, signer callback, SQLite integrity, journal mode and event high-water marks.

The current tests include both an in-memory fake for ordering/failure semantics and the SQLite backend for reopen persistence, read-only projection, competing CAS, rollback/drop rejection, path/mode/owner enforcement and two-generation publication/restart. They do not certify the production checkpoint storage/restore topology or a process-kill/volume-restore fault injection against deployment infrastructure.

The runtime takes a dedicated `snapshot_signature_verifier` callback, separate from the E09 authorization/receipt signature verifier. `SnapshotManifestEd25519Keyring` is an included callback implementation that reads the signed key ID and epoch from the domain-separated canonical message, matches the exact `(issuer_id, key_id, epoch)` trust entry, verifies Ed25519, and rejects explicitly revoked key epochs. Adding a new epoch and revoking an old tuple produces a different immutable `verifier_id`. The deployment must supply this keyring's public trust set from its controlled trust bundle and use an external HSM/KMS-backed signer; repository tests use ephemeral test keys only.

For Authority-owned publication, `publish_signed_authority_snapshot(...)` composes the existing `SQLiteEvidenceSnapshotPublisher` with manifest signing and checkpoint CAS. It creates a fresh immutable generation path, leaves prior generations intact, and returns the exact committed snapshot and manifest paths. The lower-level publisher has an opt-in `replace_existing=False` mode backed by an exclusive filesystem link so concurrent publication cannot silently overwrite an immutable generation.

