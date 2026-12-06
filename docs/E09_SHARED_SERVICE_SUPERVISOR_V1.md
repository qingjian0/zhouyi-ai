# E09 / E12-A6 shared service supervisor v1

Status: deployment-composition code and Linux process integration test. This is not a production deployment configuration.

## Ownership model

`prototype.e09_service_supervisor` is the host process. It does not construct databases, signers, verifiers, workload credentials, or lifecycle ledgers. It launches three service-owned processes in the fixed dependency order:

1. `e09-authority` — factory wraps the existing `E09AuthorityRuntime(native_ipc=True)`.
2. `e09-verifier` — factory wraps the existing read-only `E09VerifierRuntime` and the deployment's signed snapshot/checkpoint verifier.
3. `e12a6-writer` — factory wraps the existing `E12A6UDSWriterApplication` and its `E12A6WriterRuntime`.

Factories are deployment-owned adapters, configured by an absolute Python `module:function` reference. Each service owns its existing runtime, socket and private storage. The supervisor does not create a second database, IPC server, evidence ledger, snapshot, or signing key.

## Deployment manifest

The manifest is a root-owned, non-symlink UTF-8 JSON file, at most 1 MiB, not group/world writable, with the closed schema:

```json
{
  "schema_version": 1,
  "services": [
    {
      "service_id": "e09-authority",
      "uid": 0,
      "gid": 0,
      "supplementary_gids": [],
      "working_directory": "/absolute/protected/application",
      "config_path": "/absolute/protected/config/authority.json",
      "socket_path": "/absolute/run/authority/authority.sock",
      "startup_timeout_seconds": 30,
      "shutdown_timeout_seconds": 15
    }
  ]
}
```

The fragment above is a schema illustration only, not a runnable or recommended identity assignment. A real manifest must contain all three service entries, use distinct provisioned UIDs (none equal to the supervisor UID), valid primary/supplementary GIDs, absolute paths and timeouts in the range 0.1–300 seconds. Entries must appear Authority, Verifier, Writer. The supervisor requires Linux/POSIX root privileges so it can set the child UID/GID and supplementary groups.

Each service config file is a separate root-owned JSON object with this exact schema:

- `schema_version=1`, the matching `service_id`, `expected_uid`, and `expected_gid`;
- `factory`, a controlled `module:function` entrypoint;
- `factory_config`, the deployment-supplied arguments for that existing runtime.

The service daemon independently checks its effective UID and primary GID against the service config before loading the factory. Deployment config should be root-owned and readable only by the relevant service group (for example 0640); the manifest and config files must not be group/world writable. The supervisor rejects common inline-secret fields. Factory config must contain secret *references*, not private-key bytes, passwords, bearer tokens, or credentials. Resolve those references through the host's protected credential store/KMS/HSM adapter; never commit secret values or production UID/GID assumptions.

## Socket and readiness contract

The supervisor requires the runtime factory config and manifest socket paths to match exactly. It validates each socket parent before starting a process: the directory must be a real non-symlink directory owned by that service UID, with the configured primary service GID and exact runtime mode. It also validates every ancestor of privileged config and working-directory paths; replaceable group/world-writable ancestors are rejected. Root-owned sticky directories such as `/tmp` are allowed because the sticky bit prevents untrusted users from renaming another owner's protected child.

- Authority: setgid socket parent mode 02710, group-scoped socket mode 0660, socket GID equal to the service primary GID.
- Verifier: service-owned socket parent mode 0710, group-scoped socket mode 0660, socket GID equal to the service primary GID.
- Writer: private socket parent mode 0700 and socket mode 0600; no shared socket GID.

Each factory config must explicitly allow the supervisor UID in the service's health-probe UID set. The supervisor accepts the daemon's READY envelope only when service ID, PID and UID match the process it launched, and then requires the existing service-specific bounded authenticated UDS health client to return the exact ready response. Bind/listen alone is not readiness.

Do not reuse the supervisor UID as a service UID or business client. Do not add the supervisor to business workload allowlists except for the narrow health operation. Health responses contain only the fixed service/protocol identity.

## Lifecycle and failure behaviour

- Startup order is Authority → Verifier → Writer. Every service must emit READY and pass authenticated health before the next starts.
- Any start/readiness failure triggers reverse-order rollback. A process that exits unexpectedly causes siblings to be drained and the supervisor to exit non-zero for the host service manager to restart.
- Normal shutdown is Writer → Verifier → Authority. Each service receives SIGTERM and closes through its existing runtime's bounded drain method.
- If a downstream service misses its drain deadline, shutdown stops at that service: upstream dependencies remain running until the downstream service has completed its drain. Retries resume from the still-running downstream service rather than advancing the dependency chain.
- The supervisor never sends SIGKILL on a drain timeout; this avoids killing a dispatcher while its runtime still owns a database/lock. It keeps retrying graceful close and leaves the process alive for operator/service-manager intervention.
- Each child records the supervisor PID and monitors for parent loss, so a SIGKILL/crash of the supervisor still triggers service-owned graceful shutdown. This is a fallback, not a replacement for systemd/container process-group supervision.
- Stale socket paths are not deleted automatically. Startup fails closed; an operator must verify ownership/inode and clean a stale path.

## systemd host service

The repository includes `deploy/systemd/zhouyi-ai-e09-stack.service` as a deployment template. Install it at `/etc/systemd/system/zhouyi-ai-e09-stack.service`, install the application read-only at `/opt/zhouyi-ai`, and provision the root-owned deployment manifest at `/etc/zhouyi-ai/deployment.json` plus each service config.

The unit uses `Type=notify`: the supervisor sends `READY=1` only after all three child processes have reported their expected PID/UID and passed their authenticated health RPC. It sends `STOPPING=1` before reverse-order drain. `KillMode=mixed`, `TimeoutStopSec=infinity`, and `SendSIGKILL=no` prevent systemd from force-killing a dispatcher after a stop deadline. If the supervisor itself disappears, children detect parent loss and close through their runtime owner.

The template enables `ProtectSystem=strict` and makes only `/var/lib/zhouyi-ai` and `/run/zhouyi-ai` writable. Provision the service-owned database/snapshot/socket directories beneath those roots, or adjust `ReadWritePaths` to match the absolute paths in the deployment manifest. `CapabilityBoundingSet` retains only the UID/GID switching and filesystem override capabilities needed by the root supervisor; it does not supply runtime credentials. Network access remains available for deployment KMS/secret providers.

After reviewing paths and identities: `systemctl daemon-reload`, `systemctl enable --now zhouyi-ai-e09-stack.service`, then inspect `systemctl status` and `journalctl -u zhouyi-ai-e09-stack.service`. This is a unit template and contract, not a claim that a host or production secret configuration has been provisioned in CI.

## Acceptance evidence and limitations

`tests.test_e09_service_supervisor` starts the real supervisor as root, launches three fake protocol-compatible runtimes under three distinct service UIDs, verifies all three existing authenticated health clients, performs reverse-order graceful shutdown and confirms socket cleanup. Unit regressions verify that a failed Writer drain preserves Verifier and Authority, including during startup rollback, and that privileged path checks reject replaceable writable ancestors. It then makes Verifier startup fail and verifies Authority rollback and that Writer was never started. This proves supervisor/daemon process and readiness orchestration mechanics; it does not certify the production runtime factories, real cryptographic identities, KMS/HSM integration, production filesystem provisioning or host init-system policy.

Production rollout still requires deployment-owner-supplied service factories, unique UIDs/GIDs, socket and database directories, secret references, E09 signer/verifier keyrings, the #728 independent monotonic checkpoint backend, and an external process manager. Keep the service configs and deployment manifest outside the repository.
