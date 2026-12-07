# E09 / E12-A6 Process Isolation and IPC Contract v1

Status: design baseline for Issue #282; this document does not claim process isolation is implemented.
Date: 2026-11-12
Stack base: PR #278 head `9f8cfafa7e126a9862fe5bb8f48a95db3af7753d`.

## 1. Security objective

Remove learner/evaluator access to the E09 and E12-A6 SQLite files. Python facades are policy boundaries only; they are not security boundaries while callers share a process, store object, filesystem permissions or signing keys.

The security boundary is the combination of distinct OS service identities, exclusive database/key access, authenticated IPC with server-derived peer identity, narrow versioned schemas, durable idempotency/replay controls, and process-level adversarial/crash-recovery tests.

## 2. Target process topology

| Process | OS identity | Database access | Signing material | Exposed operations |
|---|---|---|---|---|
| Observer / ingress | `zhouyi-observer` | none | none | submit raw observation input and request trusted Observation append; no learner/evaluator DB access |
| Learner / SROK | `zhouyi-learner` | none | none | append learner commits/structures/revisions; read learner-safe projection; never read unrevealed target/feedback |
| Evaluator | `zhouyi-evaluator` | none | none | append reveal for an authorized committed prediction; no learner DB access |
| E09 Authority | `zhouyi-e09-authority` | read/write E09 DB + input payload vault | authorization issuer key through KMS/HSM | authenticated append; payload APIs; role-filtered reads |
| E09 Verifier | `zhouyi-e09-verifier` | read-only E09 snapshot/DB | receipt signer through KMS/HSM | verify ancestry/provenance; issue signed receipts |
| E12-A6 Writer | `zhouyi-e12-writer` | read/write ZPCM/E12-A6 DB | no E09 private key | verify receipt; recompute coordination; atomically consume receipt |
| Analytics | separate identity | read-only exported projections | none | bounded, redacted queries |

Learner/evaluator must not share an OS account with Authority, Verifier or Writer. They must not belong to database-owning groups or traverse service database directories.

## 3. IPC transport choice

### First implementation: Linux Unix domain sockets

Use Unix domain stream sockets with:
- socket path under a service-owned directory, e.g. `/run/zhouyi/e09-authority.sock`;
- directory mode `0750`, socket mode `0660`, owner `zhouyi-e09-authority`, group limited to explicitly authorized clients;
- Linux `SO_PEERCRED` (PID/UID/GID) read by the server immediately after accept;
- server-side UID/GID-to-workload mapping from a root-owned, non-writable policy file;
- no client-supplied role, workload ID, scope grant or authentication method;
- initially one request per connection; connection pooling only after framing/cancellation semantics are tested.

Socket permissions are an outer gate, not the complete authorization decision. The server maps kernel peer identity to a workload principal and checks operation, role, scope, episode and track. Never trust UID/PID fields in JSON.

### Group-scoped socket parent modes (2026-12-06 implementation note)

`E09AuthorityRuntime` retains `socket_parent_mode=0710` by default for compatibility. A deployment may opt into `socket_parent_mode=02710` when the service UID is not a member of the client group: the setgid directory makes the socket inherit the configured group, while the service does not need an ambient `chown` privilege. The directory must be created by deployment provisioning with the configured owner/group and exact `02710` mode; the server validates it and still creates a `0660` socket. Database storage remains in a separate service-only `0700` directory with a `0600` database file.

`tests.test_e09_authority_runtime.E09AuthorityRuntimeTests.test_native_authority_runtime_is_owned_by_a_distinct_os_service_process` exercises an actual Authority process under a distinct UID and an Observer process under another UID, including private-database denial, kernel-authenticated IPC, socket ownership/mode, shutdown cleanup, and same-event replay after service restart. CI uses test-only authenticator/signer implementations; it is process/OS-boundary evidence, not production key-management or deployment certification.

### Authenticated local readiness probes (2026-12-06)

The existing Authority, Verifier and E12-A6 Writer UDS endpoints now expose a narrow health-only operation. No extra socket, HTTP listener or database owner is introduced.

| Service | Request | Success result | Client |
|---|---|---|---|
| E09 Authority | `protocol_version=e09-authority-ipc@1`, `operation=health` | `service=e09-authority`, `status=ready` | `E09AuthorityIPCClient.health()` |
| E09 Verifier | `operation=health@1` | `service=e09-verifier`, `status=ready`, `protocol_version=e09-verifier-ipc@1` | `E09VerifierIPCClient.health()` |
| E12-A6 Writer | `version=1`, `operation=health` | `service=e12a6-writer`, `status=ready`, `version=1` | `E12A6UDSWriterClient.health()` |

Each service receives a deployment-supplied `health_probe_uids` set. Those UIDs are added to the socket transport allowlist but are rejected from all business operations: they do not map to an Authority workload credential, Verifier scope grant or Writer submitter binding. Configuration rejects any overlap with business UIDs and the service's own UID. A successful probe performs only a read-only `SELECT 1` against the service's already-open database handle and returns the fixed schema above; it never returns database paths, event counts, workload identities or credentials.

All three client probes use bounded socket deadlines (at most one second for Authority and Writer; Verifier defaults to one second and caps configuration at five seconds). A timeout, malformed frame, unauthorized peer, closed database or missing runtime is **not ready**. The existing UDS dispatchers are serial; a long-running request can delay a health probe, in which case the short deadline intentionally fails rather than declaring readiness based on socket existence.

Readiness establishes only that the local service process, authenticated IPC handler and its owned SQLite connection can answer a read-only query. It does not prove that another service is ready, that checkpoint storage is outside the rollback domain, or that production KMS/HSM keys and external credentials are provisioned. Deployment composition must probe each service independently and apply its own startup dependency order and restart policy.

### Later remote transport

Use mutually authenticated TLS with pinned workload trust roots, certificate rotation/revocation, SAN-to-workload mapping and the same authorization policy. Do not expose unauthenticated TCP or bearer-token-only endpoints.

Windows is not part of the first Linux UDS implementation. A later Windows transport must use named pipes with server-side peer identity and ACLs; it must not silently fall back to loopback TCP.

## 4. Wire protocol

Transport v1 uses UTF-8 JSON with a 4-byte unsigned big-endian frame length.

Request envelope:
- `protocol`: fixed string `zhouyi-ipc/1`;
- `request_id`: caller-generated UUID for tracing only;
- `operation_id`: stable idempotency key for a mutating operation;
- `operation`: allowlisted operation name;
- `deadline_ms`: bounded relative deadline, capped by server policy;
- `body`: operation-specific strict object.

Response envelope: `protocol`, `request_id`, `status`, `body`. Errors use stable machine-readable codes and bounded redacted messages. Never return stack traces, raw labels, database paths, secrets or private-key material.

Initial hard limits:
- maximum frame: 4 MiB, rejected before allocation;
- maximum nesting depth: 32;
- maximum list length: 10,000;
- maximum string length: 256 KiB;
- reject duplicate JSON object keys, NaN/Infinity, unknown fields and malformed types;
- enforce server-owned execution deadlines and per-peer concurrency limits;
- use canonical JSON for request digests and idempotency binding.

These are protocol ceilings, not per-operation allowances. Operation-specific limits should be smaller.

## 5. E09 Authority API

The secure adapter must no longer receive `SQLiteEvidenceStore`, a database path or a raw store client. Define a transport-neutral `E09AuthorityClient` protocol, implemented by an in-process test client and a Unix-socket RPC client.

Allowlisted operations:
- `observation.put_input`: observer-only; Authority validates peer role/scope, writes content-addressed input payload and returns digest reference;
- `observation.append`: observer-only; domain tuple derived from configured registry;
- `observation.read_input`: observer/learner only; returns input payload, never reveal labels;
- `prediction.commit`: learner-only; requires exact prior Observation causal reference;
- `evidence.reveal`: evaluator-only; requires exact prior Commit causal reference;
- `structure.append`, `revision.append`: learner-only; preserve existing scope/track/parent/support/causation checks;
- `episode.read_for_learner`: redacted projection excluding `target_or_feedback`, raw reveal payloads and evaluator-only fields;
- `episode.read_for_evaluator`: authorized evaluator view;
- `health`: non-sensitive readiness and protocol version only.

Do not expose generic `append_event`, arbitrary SQL, arbitrary file paths, unscoped replay or raw database handles.

### Data-flow correction required

The current secure adapter still writes payload-vault records directly through `store.put_payload`, reads through `store.get_payload`, and uses the store for replay/memory projection. It also stores reveal content in E09 event payloads. These database dependencies must be removed from learner/evaluator processes before claiming isolation.

Authority owns payload persistence. Learner input reads are explicitly role-filtered. Evaluator reveal writes are isolated. Raw target/feedback is readable only to the Verifier and authorized evaluator process; learner-facing replay must not return it.

## 6. E09 Verifier API

Verifier has a separate OS identity and read-only E09 data access. It must not share Authority's write-capable connection object.

Allowlisted operation:
- `receipt.issue`: accepts episode, scope, track, candidate/authorization references and expected branch bindings; derives evidence domain provenance from durable Observation ancestry; validates exact Observation → Commit → Reveal lineage; signs a short-lived receipt for fixed audience `e12a6-writer`.

Receipt requirements: strict schema version; issuer/verifier key ID and key epoch; audience, scope, episode, learner track and exact evidence set; issued-at/expiry from verifier-owned clock; cryptographically random nonce and unique receipt ID; signature over canonical bytes; maximum TTL; public-key trust bundle pinned by Writer out of band.

Verifier private key stays in KMS/HSM. Verifier receipt signer must be separate from the E09 authorization issuer key/process unless a documented key-separation exception is approved.

## 7. E12-A6 Writer API

Writer is the sole process with write permission to the ZPCM/E12-A6 database. It has no E09 database dependency and no E09 private signing key.

Allowlisted operation:
- `candidate.submit_authorized_merge`: authenticated candidate submitter sends typed proposals, base state, branch snapshots, selected proposal IDs, grammar version and signed receipt.

Writer must authenticate peer identity, enforce candidate_submitter role and exact scope, verify receipt signature/audience/expiry/key epoch/nonce/binding, recompute CSG-GCR typed coordination inside Writer, compare recomputed parent/branches/authorization evidence/candidate evidence to the signed receipt, and atomically persist redacted evidence/candidate/receipt consumption.

Retries are idempotent by receipt ID + nonce + canonical request digest. Do not accept a serialized Python `VerifiedBranchMergeAuthorization` capability or caller-precomputed merge result.

## 8. Database and filesystem permissions

Use service-owned directories, restrictive umask and explicit ownership:
- E09 DB/raw reveal vault: owner `zhouyi-e09-authority`, mode `0600`; Verifier receives read-only access through a consistent snapshot or a separately tested read-only group with correct SQLite journal semantics.
- E12/ZPCM DB: owner `zhouyi-e12-writer`, mode `0600`; no E09 process or learner/evaluator access.
- KMS/HSM access: Authority can request authorization signatures; Verifier can request receipt signatures; Writer can verify public keys only.
- IPC socket directories: service-owned, non-world-writable, no symlink following; stale sockets removed safely at startup.
- Logs exclude raw inputs, labels, credentials, private key material and sensitive receipt payloads.

Prefer a transactionally consistent E09 snapshot for Verifier if shared SQLite WAL sidecar access cannot be made safe. Never copy a live DB file without a consistent SQLite backup/snapshot operation.

## 9. Idempotency, replay and crash semantics

- Request ID is correlation only, not an idempotency key.
- Mutating operations require operation-specific idempotency key and canonical request digest.
- Same key + same digest returns original durable result; same key + different digest is a hard conflict.
- E09 event IDs and sequence CAS remain authoritative for event append.
- E12 receipt ID and nonce are consumed in the same transaction as candidate/evidence persistence.
- If a process dies after commit but before response, retry returns committed result without duplicate writes; before commit, retry may safely execute.
- Deadline expiration before commit aborts; after commit, retry reports committed status rather than claiming rollback.
- Startup performs integrity/replay validation before accepting requests.

## 10. Rollback and key lifecycle

SQLite digests/hash chains alone do not detect restoration of an older internally consistent snapshot. Production needs an external monotonic checkpoint, for example a separately administered append-only store or KMS-backed monotonic service recording service identity, database epoch, last sequence, root digest and timestamp.

Refuse startup or require explicit recovery authorization if local state is behind the last trusted checkpoint. Key rotation requires overlapping public-key trust windows, revocation epochs and receipt TTL limits.

## 11. Verification plan and acceptance gates

### Gate A — transport correctness
Test frame truncation, oversized frames, invalid UTF-8/JSON, duplicate keys, unknown fields, malformed schemas, slow-client timeouts, spoofed body identity fields, unauthorized UIDs, wrong role/scope/episode/track, cancellation and bounded concurrency.

### Gate B — process/filesystem isolation
Run tests as distinct OS users:
- learner cannot open E09 DB, raw reveal vault or E12 DB;
- evaluator cannot open E09 DB or E12 DB;
- Verifier can read E09 but cannot write;
- Authority can write E09 but cannot write E12;
- Writer can write E12 but cannot read E09;
- no workload can enumerate service-owned secret/key files.

### Gate C — end-to-end recovery
Kill processes before/after each E09 append and receipt issue, and before/after E12 atomic bundle commit. Test retries, duplicate receipt/nonce, stale sequence, expiry, backup restore/checkpoint verification, multi-process contention and concurrent duplicate requests.

### Gate D — end-to-end vertical slice
Separate observer and learner processes, both without DB handles:
`Observer Input → Authority RPC (payload + Observation) → Learner reads authorized input → Commit RPC → Evaluator Reveal RPC → Verifier Receipt RPC → E12 Writer RPC → ZPCM durable commit → restart/replay`.

The test must inspect OS file permissions and process identities, not merely mock credentials or instantiate two Python objects.

## 12. Migration sequence

1. Replace adapter's concrete `E09AuthorityService` and `SQLiteEvidenceStore` dependencies with narrow transport-neutral protocols; retain in-process implementation for unit tests.
2. Add Linux UDS Authority server/client, kernel peer identity mapping, strict framed JSON and role-filtered reads/payload APIs.
3. Add Verifier process with read-only E09 snapshot and independent receipt signer.
4. Add Writer RPC with typed DTO serialization, server-side recomputation and atomic ZPCM persistence.
5. Add OS deployment harness with service users, directories, permissions and explicit configuration.
6. Add adversarial process tests proving negative access-control properties and kill/restart recovery.
7. Add external checkpoint, KMS/HSM integration, key rotation/revocation, monitoring and backup restore drill.

No phase may claim full process isolation until Gates A–D pass on the target deployment OS.


## 12. E09 consistent snapshot publication

Implementation slice: `prototype/e09_snapshot_publisher.py` (PR #302).

The Authority database must not be copied with filesystem byte-copy operations
while SQLite is live. The publisher opens the source in SQLite read-only mode
(without `immutable=1`) and uses `Connection.backup()`, allowing SQLite to
coordinate a transactionally consistent image of the main database and any
committed WAL content visible to the backup operation.

Publication protocol:

1. The destination directory is pre-provisioned for the Verifier identity and
   must not be group/world writable. The publisher does not create service
   directories or change their ownership.
2. A private lock file and Linux `flock(LOCK_EX)` serialize publishers for a
   destination. This prevents an older, slower backup from replacing a newer
   completed publication.
3. SQLite backs up into a unique temporary file in the destination directory.
   The publisher verifies required E09 tables and `PRAGMA integrity_check`,
   switches the result to standalone `DELETE` journal mode, closes all SQLite
   handles, sets mode `0600`, and fsyncs the file.
4. `os.replace()` atomically publishes the complete database; the containing
   directory is then fsynced before success is returned.
5. Existing destination `-wal`/`-shm` sidecars cause a fail-closed refusal.
   The publisher never deletes sidecars that could belong to active readers.

The snapshot is a point-in-time read model, not a second event ledger. The
Authority database remains authoritative. The publisher does not alter the
source DB, event sequence, idempotency table or payload vault. A later
publication replaces the snapshot atomically; readers that already opened the
old file continue reading their old inode, while new readers open the new file.

Operational limitations still apply: service-account ownership, source read
permissions, KMS key separation, external monotonic anti-rollback checkpoints,
crash/restart orchestration and adversarial cross-UID tests must be validated
in the deployment environment. Atomic rename protects publication visibility;
it does not by itself provide anti-rollback across host restore or malicious
filesystem rollback.


## 13. E09 verifier snapshot publisher integration

The consistent snapshot publisher is now carried on the `dev` security line as `prototype/e09_snapshot_publisher.py`. It uses SQLite Online Backup, serializes publishers with `flock`, validates required tables and database integrity, produces a standalone `DELETE`-journal snapshot, and atomically replaces the destination after `fsync`.

The publication directory must be pre-provisioned as Authority-owned, Verifier-reader-group-owned mode `0750`. The snapshot file is Authority-owned, Verifier-reader-group-owned mode `0440`, matching `E09VerifierRuntime`'s filesystem gate. The publisher does not create service directories or silently change directory ownership.

This is only a consistency and atomic-publication boundary. It does not sign a snapshot manifest or prevent rollback to an older valid snapshot. Those controls require a signed generation/high-water manifest and an external monotonic checkpoint that is not writable or rollbackable by the Verifier host account. Keep Issue #282 open until that verifier-startup gate and production checkpoint adapter are implemented and tested.
