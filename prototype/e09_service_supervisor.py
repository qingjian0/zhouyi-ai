"""Fail-closed deployment composition for the existing E09/E12-A6 services.

This supervisor owns process order and health checks only. Each service remains
owned by its existing runtime class and private database. UID/GID, socket paths,
runtime factories, and secret references are deployment-provided.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import grp
import json
import os
from pathlib import Path
import pwd
import select
import signal
import socket
import stat
import subprocess
import sys
import time
from typing import Any


SERVICE_ORDER = ("e09-authority", "e09-verifier", "e12a6-writer")
_SECRET_KEYS = {
    "password", "secret", "secret_value", "access_token", "refresh_token",
    "private_key", "private_key_bytes", "signing_key", "signing_key_bytes",
    "credential", "credential_value", "bearer_token",
}


class DeploymentSupervisorError(RuntimeError):
    """The shared service composition cannot safely start or stop."""


@dataclass(frozen=True)
class ServiceSpec:
    service_id: str
    uid: int
    gid: int
    supplementary_gids: tuple[int, ...]
    working_directory: Path
    config_path: Path
    socket_path: Path
    socket_parent_mode: int
    socket_gid: int | None
    startup_timeout: float
    shutdown_timeout: float


@dataclass
class RunningService:
    spec: ServiceSpec
    process: subprocess.Popen
    ready: bool = False
    output_thread: Any | None = None


def _systemd_notify(state: str) -> bool:
    """Send one datagram to systemd's optional NOTIFY_SOCKET."""
    if not isinstance(state, str) or not state or "\x00" in state:
        raise DeploymentSupervisorError("systemd notification state is invalid")
    target = os.environ.get("NOTIFY_SOCKET")
    if not target:
        return False
    address = "\x00" + target[1:] if target.startswith("@") else target
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
            client.connect(address)
            client.sendall(state.encode("utf-8"))
    except OSError as exc:
        raise DeploymentSupervisorError("systemd readiness notification failed") from exc
    return True


def _pairs_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _read_protected_json(path: Path, *, label: str) -> dict[str, Any]:
    if not path.is_absolute():
        raise DeploymentSupervisorError(f"{label} path must be absolute")
    try:
        resolved = path.resolve(strict=True)
        info = path.lstat()
    except OSError as exc:
        raise DeploymentSupervisorError(f"{label} is unavailable") from exc
    if resolved != path:
        raise DeploymentSupervisorError(f"{label} path must not traverse a symlink or dot segment")
    _check_trusted_directory_chain(path.parent, label=f"{label} parent")
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise DeploymentSupervisorError(f"{label} must be a regular non-symlink file")
    if info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022:
        raise DeploymentSupervisorError(f"{label} must be root/supervisor-owned and not group/world writable")
    if info.st_size > 1_048_576:
        raise DeploymentSupervisorError(f"{label} exceeds 1 MiB")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_pairs_no_duplicates,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise DeploymentSupervisorError(f"{label} is not valid UTF-8 JSON") from exc
    if not isinstance(value, dict):
        raise DeploymentSupervisorError(f"{label} must contain a JSON object")
    return value


def _check_trusted_directory_chain(
    path: Path, *, label: str, include_leaf: bool = True,
) -> None:
    """Reject replaceable ancestors of privileged config and code paths.

    Root-owned sticky directories such as /tmp are safe traversal anchors:
    their sticky bit prevents an untrusted user from renaming another owner's
    protected child. Other ancestors must be root/supervisor-owned and not
    group/world writable.
    """
    directories = (path, *path.parents) if include_leaf else tuple(path.parents)
    for directory in directories:
        try:
            info = directory.lstat()
        except OSError as exc:
            raise DeploymentSupervisorError(f"{label} ancestor is unavailable") from exc
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode):
            raise DeploymentSupervisorError(f"{label} ancestors must be real directories")
        if info.st_uid not in (0, os.geteuid()):
            raise DeploymentSupervisorError(f"{label} ancestor is not root/supervisor-owned")
        writable_by_others = bool(info.st_mode & 0o022)
        safe_sticky_root = info.st_uid == 0 and bool(info.st_mode & stat.S_ISVTX)
        if writable_by_others and not safe_sticky_root:
            raise DeploymentSupervisorError(
                f"{label} ancestor must not be group/world writable unless root-sticky"
            )


def _check_protected_directory(path: Path, *, label: str) -> None:
    try:
        resolved = path.resolve(strict=True)
    except OSError as exc:
        raise DeploymentSupervisorError(f"{label} is unavailable") from exc
    if resolved != path:
        raise DeploymentSupervisorError(f"{label} must not traverse symlinks or dot segments")
    _check_trusted_directory_chain(path, label=label)


def _check_socket_parent(path: Path, *, uid: int, gid: int, mode: int, label: str) -> None:
    try:
        resolved = path.resolve(strict=True)
        info = path.lstat()
    except OSError as exc:
        raise DeploymentSupervisorError(f"{label} is unavailable") from exc
    if resolved != path:
        raise DeploymentSupervisorError(f"{label} must not traverse symlinks or dot segments")
    _check_trusted_directory_chain(path, label=label, include_leaf=False)
    if (stat.S_ISLNK(info.st_mode) or not stat.S_ISDIR(info.st_mode)
            or info.st_uid != uid or info.st_gid != gid
            or stat.S_IMODE(info.st_mode) != mode):
        raise DeploymentSupervisorError(
            f"{label} must be service-owned with group {gid} and mode {mode:04o}"
        )


def _contains_inline_secret(value: Any) -> bool:
    if isinstance(value, dict):
        for key, nested in value.items():
            normalized = str(key).lower()
            if normalized in _SECRET_KEYS:
                return True
            if _contains_inline_secret(nested):
                return True
    elif isinstance(value, list):
        return any(_contains_inline_secret(item) for item in value)
    return False


def load_service_specs(manifest_path: str | Path) -> tuple[ServiceSpec, ...]:
    if os.name != "posix" or not hasattr(os, "geteuid"):
        raise DeploymentSupervisorError("service supervisor requires a POSIX host")
    if os.geteuid() != 0:
        raise DeploymentSupervisorError("service supervisor must run with privilege to set deployment UIDs/GIDs")
    manifest = _read_protected_json(Path(manifest_path), label="deployment manifest")
    if set(manifest) != {"schema_version", "services"} or manifest.get("schema_version") != 1:
        raise DeploymentSupervisorError("deployment manifest must use the exact v1 closed schema")
    services = manifest.get("services")
    if not isinstance(services, list) or len(services) != len(SERVICE_ORDER):
        raise DeploymentSupervisorError("deployment manifest must define Authority, Verifier and Writer exactly once")

    specs = []
    seen_uids = set()
    for expected_service, raw in zip(SERVICE_ORDER, services):
        required = {
            "service_id", "uid", "gid", "supplementary_gids",
            "working_directory", "config_path", "socket_path",
            "startup_timeout_seconds", "shutdown_timeout_seconds",
        }
        if not isinstance(raw, dict) or set(raw) != required:
            raise DeploymentSupervisorError("each service entry must use the exact v1 closed schema")
        if raw["service_id"] != expected_service:
            raise DeploymentSupervisorError("services must be ordered Authority, Verifier, Writer")
        uid, gid = raw["uid"], raw["gid"]
        if type(uid) is not int or uid < 0 or uid == os.geteuid():
            raise DeploymentSupervisorError("each service UID must be non-negative and distinct from supervisor UID")
        if type(gid) is not int or gid <= 0:
            raise DeploymentSupervisorError("service GID must be a positive non-root integer")
        if uid in seen_uids:
            raise DeploymentSupervisorError("Authority, Verifier and Writer must use distinct OS UIDs")
        seen_uids.add(uid)
        extra = raw["supplementary_gids"]
        if (not isinstance(extra, list)
                or any(type(item) is not int or item < 0 for item in extra)
                or 0 in extra or len(extra) != len(set(extra)) or gid in extra):
            raise DeploymentSupervisorError("supplementary GIDs must be unique non-negative integers")
        try:
            pwd.getpwuid(uid)
            grp.getgrgid(gid)
            for supplementary_gid in extra:
                grp.getgrgid(supplementary_gid)
        except KeyError as exc:
            raise DeploymentSupervisorError("service UID or GID is not provisioned on this host") from exc

        cwd = Path(raw["working_directory"])
        config_path = Path(raw["config_path"])
        socket_path = Path(raw["socket_path"])
        if not cwd.is_absolute() or not config_path.is_absolute() or not socket_path.is_absolute():
            raise DeploymentSupervisorError("working directory, config and socket paths must be absolute")
        _check_protected_directory(cwd, label=f"{expected_service} working directory")
        config = _read_protected_json(config_path, label=f"{expected_service} service config")
        config_info = config_path.lstat()
        if (config_info.st_uid != 0 or config_info.st_gid != gid
                or not config_info.st_mode & stat.S_IRGRP
                or config_info.st_mode & 0o007):
            raise DeploymentSupervisorError(
                f"{expected_service} service config must be root-owned, service-group-readable and not world-accessible"
            )
        if set(config) != {"schema_version", "service_id", "expected_uid", "expected_gid", "factory", "factory_config"}:
            raise DeploymentSupervisorError(f"{expected_service} service config must use the exact v1 schema")
        if (config.get("schema_version") != 1 or config.get("service_id") != expected_service
                or config.get("expected_uid") != uid or config.get("expected_gid") != gid):
            raise DeploymentSupervisorError(f"{expected_service} service config identity does not match the deployment manifest")
        factory_config = config.get("factory_config")
        if not isinstance(factory_config, dict):
            raise DeploymentSupervisorError(f"{expected_service} factory_config must be an object")
        if _contains_inline_secret(factory_config):
            raise DeploymentSupervisorError(
                f"{expected_service} factory_config contains inline secret material; use deployment secret references"
            )
        if factory_config.get("socket_path") != str(socket_path):
            raise DeploymentSupervisorError(f"{expected_service} socket path differs from the runtime factory config")
        expected_socket_modes = {
            "e09-authority": {0o2710},
            "e09-verifier": {0o710},
            "e12a6-writer": {0o700},
        }
        socket_parent_mode = factory_config.get("socket_parent_mode")
        if type(socket_parent_mode) is not int or socket_parent_mode not in expected_socket_modes[expected_service]:
            raise DeploymentSupervisorError(f"{expected_service} socket parent mode does not match runtime policy")
        socket_gid = factory_config.get("socket_gid")
        if expected_service == "e12a6-writer":
            if socket_gid is not None:
                raise DeploymentSupervisorError("writer socket must not expose a group-shared endpoint")
        elif type(socket_gid) is not int or socket_gid != gid:
            raise DeploymentSupervisorError(f"{expected_service} socket GID must equal its service primary GID")
        health_probe_uids = factory_config.get("health_probe_uids")
        if (not isinstance(health_probe_uids, list)
                or any(type(item) is not int or item < 0 for item in health_probe_uids)
                or len(health_probe_uids) != len(set(health_probe_uids))
                or os.geteuid() not in health_probe_uids):
            raise DeploymentSupervisorError(f"{expected_service} must explicitly authorize the supervisor UID for readiness probes")
        _check_socket_parent(socket_path.parent, uid=uid, gid=gid,
                             mode=socket_parent_mode, label=f"{expected_service} socket parent")
        if len(os.fsencode(str(socket_path))) >= 104:
            raise DeploymentSupervisorError(f"{expected_service} socket path exceeds Linux AF_UNIX limit")
        if socket_path.exists() or socket_path.is_symlink():
            raise DeploymentSupervisorError(f"{expected_service} socket path already exists; stale paths require operator inspection")
        startup = raw["startup_timeout_seconds"]
        shutdown = raw["shutdown_timeout_seconds"]
        for value, label in ((startup, "startup"), (shutdown, "shutdown")):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not 0.1 <= value <= 300):
                raise DeploymentSupervisorError(f"{expected_service} {label} timeout must be in [0.1, 300] seconds")
        specs.append(ServiceSpec(
            service_id=expected_service,
            uid=uid,
            gid=gid,
            supplementary_gids=tuple(extra),
            working_directory=cwd,
            config_path=config_path,
            socket_path=socket_path,
            socket_parent_mode=socket_parent_mode,
            socket_gid=socket_gid,
            startup_timeout=float(startup),
            shutdown_timeout=float(shutdown),
        ))
    primary_gids = {item.gid for item in specs}
    if len(primary_gids) != len(specs):
        raise DeploymentSupervisorError("Authority, Verifier and Writer must use distinct primary GIDs")
    supplementary_sets = [set(item.supplementary_gids) for item in specs]
    for index, item in enumerate(specs):
        if supplementary_sets[index] & (primary_gids - {item.gid}):
            raise DeploymentSupervisorError(
                f"{item.service_id} supplementary groups must not include another service's primary GID"
            )
        for other_index in range(index):
            if supplementary_sets[index] & supplementary_sets[other_index]:
                raise DeploymentSupervisorError("supplementary GIDs must not be shared across services")
    return tuple(specs)


def _health_client(spec: ServiceSpec):
    if spec.service_id == "e09-authority":
        from prototype.e09_authority_ipc import E09AuthorityIPCClient
        return E09AuthorityIPCClient(spec.socket_path, timeout=1.0)
    if spec.service_id == "e09-verifier":
        from prototype.e09_verifier_runtime import E09VerifierIPCClient
        return E09VerifierIPCClient(spec.socket_path, timeout=1.0)
    from prototype.e12a6_uds_writer_application import E12A6UDSWriterClient
    return E12A6UDSWriterClient(spec.socket_path, timeout=1.0)


class E09SharedServiceSupervisor:
    """Start and drain the existing Authority → Verifier → Writer runtimes."""

    def __init__(self, specs: tuple[ServiceSpec, ...]) -> None:
        if tuple(item.service_id for item in specs) != SERVICE_ORDER:
            raise DeploymentSupervisorError("service specs must be in dependency order")
        if any(item.uid == os.geteuid() for item in specs):
            raise DeploymentSupervisorError("supervisor UID must not overlap service UIDs")
        if len({item.uid for item in specs}) != len(specs):
            raise DeploymentSupervisorError("service UIDs must be distinct")
        self.specs = specs
        self._running: list[RunningService] = []

    @property
    def running_services(self) -> tuple[RunningService, ...]:
        return tuple(self._running)

    @staticmethod
    def _base_environment() -> dict[str, str]:
        return {
            "PATH": "/usr/sbin:/usr/bin:/sbin:/bin",
            "LANG": "C.UTF-8",
            "PYTHONUNBUFFERED": "1",
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }

    def _launch(self, spec: ServiceSpec) -> RunningService:
        command = [
            sys.executable, "-m", "prototype.e09_service_daemon",
            "--config", str(spec.config_path),
            "--parent-pid", str(os.getpid()),
        ]
        try:
            process = subprocess.Popen(
                command,
                cwd=str(spec.working_directory),
                env=self._base_environment(),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                close_fds=True,
                start_new_session=True,
                user=spec.uid,
                group=spec.gid,
                extra_groups=list(spec.supplementary_gids),
            )
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            raise DeploymentSupervisorError(f"could not start {spec.service_id} service process") from exc
        running = RunningService(spec=spec, process=process)
        self._running.append(running)
        return running

    def _wait_ready(self, running: RunningService) -> None:
        spec, process = running.spec, running.process
        deadline = time.monotonic() + spec.startup_timeout
        ready_line = None
        while time.monotonic() < deadline and ready_line is None:
            if process.poll() is not None:
                raise DeploymentSupervisorError(f"{spec.service_id} exited before readiness (code {process.returncode})")
            readable, _, _ = select.select([process.stdout], [], [], min(0.1, deadline - time.monotonic()))
            if readable:
                ready_line = process.stdout.readline()
                if len(ready_line.encode("utf-8")) > 4096:
                    raise DeploymentSupervisorError(f"{spec.service_id} readiness line exceeds 4 KiB")
                break
        if not ready_line:
            raise DeploymentSupervisorError(f"{spec.service_id} did not emit readiness before its deadline")
        try:
            envelope = json.loads(ready_line)
        except json.JSONDecodeError as exc:
            raise DeploymentSupervisorError(f"{spec.service_id} emitted an invalid readiness envelope") from exc
        expected = {
            "event": "READY",
            "service_id": spec.service_id,
            "pid": process.pid,
            "uid": spec.uid,
        }
        if envelope != expected:
            raise DeploymentSupervisorError(f"{spec.service_id} readiness identity does not match the launched process")

        running.output_thread = __import__("threading").Thread(
            target=self._forward_output, args=(running,),
            name=f"{spec.service_id}-output", daemon=True,
        )
        running.output_thread.start()
        client = _health_client(spec)
        last_error: Exception | None = None
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise DeploymentSupervisorError(f"{spec.service_id} exited during authenticated readiness")
            try:
                if client.health() is not True:
                    raise DeploymentSupervisorError(f"{spec.service_id} health probe returned false")
                running.ready = True
                return
            except Exception as exc:
                last_error = exc
                time.sleep(min(0.1, max(0.0, deadline - time.monotonic())))
        raise DeploymentSupervisorError(f"{spec.service_id} authenticated readiness failed") from last_error

    @staticmethod
    def _forward_output(running: RunningService) -> None:
        stream = running.process.stdout
        if stream is None:
            return
        for line in stream:
            sys.stdout.write(f"[{running.spec.service_id}] {line}")
            sys.stdout.flush()

    def _stop_one(self, running: RunningService) -> None:
        process, spec = running.process, running.spec
        if process.poll() is None:
            process.send_signal(signal.SIGTERM)
        try:
            return_code = process.wait(timeout=spec.shutdown_timeout)
        except subprocess.TimeoutExpired as exc:
            # Never SIGKILL a service whose runtime may still be draining an
            # active dispatcher. Its owner retains DB/lock handles on failure.
            raise DeploymentSupervisorError(
                f"{spec.service_id} did not drain before its deadline; process remains alive"
            ) from exc
        self._running.remove(running)
        if running.output_thread is not None:
            running.output_thread.join(timeout=1.0)
        if return_code != 0:
            raise DeploymentSupervisorError(
                f"{spec.service_id} exited non-zero during shutdown ({return_code})"
            )

    def _rollback_started(self) -> list[str]:
        errors = []
        for running in reversed(tuple(self._running)):
            try:
                self._stop_one(running)
            except Exception as exc:
                errors.append(str(exc))
                # Preserve dependencies while a downstream service is still
                # alive and draining. A later retry resumes at this service.
                break
        return errors

    def start_all(self) -> tuple[RunningService, ...]:
        if self._running:
            raise DeploymentSupervisorError("shared services are already started")
        try:
            for spec in self.specs:
                running = self._launch(spec)
                self._wait_ready(running)
        except Exception as exc:
            rollback_errors = self._rollback_started()
            suffix = f"; rollback failures: {'; '.join(rollback_errors)}" if rollback_errors else ""
            raise DeploymentSupervisorError(f"shared service startup failed: {exc}{suffix}") from exc
        return self.running_services

    def stop_all(self) -> None:
        errors = []
        for running in reversed(tuple(self._running)):
            try:
                self._stop_one(running)
            except Exception as exc:
                errors.append(str(exc))
                # Do not stop an upstream dependency while this downstream
                # process may still be serving requests or draining work.
                break
        if errors:
            raise DeploymentSupervisorError("; ".join(errors))

    def monitor(self, *, poll_interval: float = 0.25, stop_event=None) -> None:
        if not self._running or any(not item.ready for item in self._running):
            raise DeploymentSupervisorError("all services must pass readiness before monitoring")
        while stop_event is None or not stop_event.is_set():
            exited = [item for item in self._running if item.process.poll() is not None]
            if exited:
                first = exited[0]
                try:
                    self.stop_all()
                except Exception as exc:
                    raise DeploymentSupervisorError(
                        f"{first.spec.service_id} exited unexpectedly; sibling drain failed: {exc}"
                    ) from exc
                raise DeploymentSupervisorError(
                    f"{first.spec.service_id} exited unexpectedly (code {first.process.returncode})"
                )
            if stop_event is None:
                time.sleep(poll_interval)
            else:
                stop_event.wait(poll_interval)
        try:
            _systemd_notify("STOPPING=1\nSTATUS=Draining Writer, Verifier and Authority")
        except DeploymentSupervisorError as exc:
            print(f"systemd stop notification failed: {type(exc).__name__}", file=sys.stderr, flush=True)
        self.stop_all()


def run_supervisor(manifest_path: str | Path) -> int:
    specs = load_service_specs(manifest_path)
    supervisor = E09SharedServiceSupervisor(specs)
    stop_event = __import__("threading").Event()
    old_handlers = {}

    def request_stop(signum, frame):
        stop_event.set()

    for signum in (signal.SIGTERM, signal.SIGINT):
        old_handlers[signum] = signal.signal(signum, request_stop)
    try:
        supervisor.start_all()
        _systemd_notify(
            "READY=1\nSTATUS=Authority, Verifier and Writer passed authenticated readiness"
        )
        print(json.dumps({
            "event": "READY",
            "services": [item.service_id for item in specs],
        }, separators=(",", ":")), flush=True)
        supervisor.monitor(stop_event=stop_event)
        print('{"event":"STOPPED"}', flush=True)
        return 0
    except Exception as exc:
        print(json.dumps({
            "event": "SUPERVISOR_FAILED",
            "error_type": type(exc).__name__,
            "error": str(exc)[:1024],
        }, ensure_ascii=False), file=sys.stderr, flush=True)
        # If a service missed its graceful drain deadline, retain the supervisor
        # and retry; do not force-kill the dispatcher/database owner.
        while supervisor.running_services:
            try:
                supervisor.stop_all()
            except Exception:
                time.sleep(1.0)
            else:
                break
        return 1
    finally:
        for signum, handler in old_handlers.items():
            signal.signal(signum, handler)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        return run_supervisor(args.manifest)
    except DeploymentSupervisorError as exc:
        print(f"deployment manifest rejected: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
