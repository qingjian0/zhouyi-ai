"""Deployment-owned process host for existing E09/E12-A6 service runtimes.

The service factory and its secret/config references are provisioned by the
deployment owner. This module contains no production UID, path, or credential.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import signal
import stat
import sys
import threading
import time
from typing import Any


class ServiceDaemonError(RuntimeError):
    """A service runtime cannot be safely hosted by this process."""


def _pairs_no_duplicates(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    raise ValueError(f"non-finite JSON constant is not allowed: {value}")


def _read_service_config(path: str | Path) -> dict[str, Any]:
    target = Path(path)
    if not target.is_absolute():
        raise ServiceDaemonError("service config path must be absolute")
    try:
        info = target.lstat()
    except OSError as exc:
        raise ServiceDaemonError("service config is unavailable") from exc
    if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
        raise ServiceDaemonError("service config must be a regular non-symlink file")
    if info.st_uid not in (0, os.geteuid()) or info.st_mode & 0o022:
        raise ServiceDaemonError("service config must be root/service-owned and not group/world writable")
    if not info.st_mode & stat.S_IRUSR and not os.access(target, os.R_OK):
        raise ServiceDaemonError("service config is not readable by the service identity")
    if info.st_size > 1_048_576:
        raise ServiceDaemonError("service config exceeds 1 MiB")
    try:
        value = json.loads(
            target.read_text(encoding="utf-8"),
            object_pairs_hook=_pairs_no_duplicates,
            parse_constant=_reject_constant,
        )
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        raise ServiceDaemonError("service config is not valid UTF-8 JSON") from exc
    required = {"schema_version", "service_id", "expected_uid", "expected_gid", "factory", "factory_config"}
    if not isinstance(value, dict) or set(value) != required:
        raise ServiceDaemonError("service config must use the exact v1 closed schema")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise ServiceDaemonError("unsupported service config schema version")
    if value["service_id"] not in {"e09-authority", "e09-verifier", "e12a6-writer"}:
        raise ServiceDaemonError("unknown managed service identifier")
    if type(value["expected_uid"]) is not int or value["expected_uid"] < 0:
        raise ServiceDaemonError("expected_uid must be a non-negative integer")
    if type(value["expected_gid"]) is not int or value["expected_gid"] < 0:
        raise ServiceDaemonError("expected_gid must be a non-negative integer")
    if os.geteuid() != value["expected_uid"]:
        raise ServiceDaemonError("service process UID differs from its deployment binding")
    if os.getegid() != value["expected_gid"]:
        raise ServiceDaemonError("service process GID differs from its deployment binding")
    factory = value["factory"]
    if (not isinstance(factory, str) or factory.count(":") != 1
            or any(not part for part in factory.split(":"))):
        raise ServiceDaemonError("factory must use the module:function form")
    if not isinstance(value["factory_config"], dict):
        raise ServiceDaemonError("factory_config must be a JSON object")
    return value


def _load_factory(spec: str):
    module_name, function_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    factory = getattr(module, function_name, None)
    if not callable(factory):
        raise ServiceDaemonError("configured service factory is not callable")
    return factory


def run_service(config_path: str | Path, *, expected_parent_pid: int | None = None) -> int:
    config = _read_service_config(config_path)
    if expected_parent_pid is not None:
        if type(expected_parent_pid) is not int or expected_parent_pid <= 1:
            raise ServiceDaemonError("expected parent PID is invalid")
        if os.getppid() != expected_parent_pid:
            raise ServiceDaemonError("service parent process changed before startup")
    runtime = None
    parent_pid = os.getppid()
    stop_requested = threading.Event()

    def request_stop(signum, frame):
        stop_requested.set()

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    try:
        factory = _load_factory(config["factory"])
        runtime = factory(dict(config["factory_config"]))
        if not callable(getattr(runtime, "start", None)) or not callable(
            getattr(runtime, "close", None)
        ):
            raise ServiceDaemonError("factory result must expose start() and close()")
        runtime.start()
        print(json.dumps({
            "event": "READY",
            "service_id": config["service_id"],
            "pid": os.getpid(),
            "uid": os.geteuid(),
        }, separators=(",", ":")), flush=True)
        while not stop_requested.wait(0.25):
            if expected_parent_pid is not None and os.getppid() != parent_pid:
                stop_requested.set()
                break
    except BaseException as exc:
        print(json.dumps({
            "event": "START_FAILED",
            "service_id": config.get("service_id"),
            "error_type": type(exc).__name__,
        }, ensure_ascii=False), file=sys.stderr, flush=True)
        if runtime is not None:
            while True:
                try:
                    runtime.close()
                    break
                except Exception as close_exc:
                    print(json.dumps({
                        "event": "STARTUP_CLEANUP_RETRY",
                        "service_id": config["service_id"],
                        "error_type": type(close_exc).__name__,
                    }, separators=(",", ":")), file=sys.stderr, flush=True)
                    time.sleep(1.0)
        return 1

    # Keep the service process alive and retry a failed bounded drain. Existing
    # runtime owners deliberately retain DB/lock handles when their server has
    # not drained, so a supervisor timeout must never turn into forced SIGKILL.
    while True:
        try:
            runtime.close()
            print(json.dumps({
                "event": "STOPPED",
                "service_id": config["service_id"],
                "pid": os.getpid(),
            }, separators=(",", ":")), flush=True)
            return 0
        except Exception as exc:
            print(json.dumps({
                "event": "DRAIN_RETRY",
                "service_id": config["service_id"],
                "error_type": type(exc).__name__,
            }, ensure_ascii=False), file=sys.stderr, flush=True)
            stop_requested.wait(1.0)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--parent-pid", type=int)
    args = parser.parse_args(argv)
    try:
        return run_service(args.config, expected_parent_pid=args.parent_pid)
    except ServiceDaemonError as exc:
        print(f"service daemon configuration rejected: {exc}", file=sys.stderr, flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
