from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import unittest


class SharedServiceSupervisorProcessTests(unittest.TestCase):
    def test_three_service_processes_start_probe_and_drain_in_dependency_order(self):
        sudo = shutil.which("sudo")
        if sudo is None or os.name != "posix" or not hasattr(socket, "SO_PEERCRED"):
            self.skipTest("sudo and Linux SO_PEERCRED are required")
        try:
            identities = [
                pwd.getpwnam("daemon"),
                pwd.getpwnam("nobody"),
                pwd.getpwnam("www-data"),
            ]
        except KeyError:
            self.skipTest("daemon, nobody and www-data users are required")
        if len({item.pw_uid for item in identities}) != 3:
            self.skipTest("the three service UIDs must be distinct")
        if os.geteuid() == 0:
            self.skipTest("the integration controller must be unprivileged and invoke the supervisor via sudo")

        temporary = tempfile.TemporaryDirectory(prefix="e09-shared-supervisor-")
        root = Path(temporary.name)
        self.addCleanup(temporary.cleanup)
        staging = root / "staging"
        config_dir = root / "config-files"
        staging.mkdir()
        config_dir.mkdir()
        shutil.copytree(
            Path.cwd() / "prototype", staging / "prototype",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        shutil.copytree(
            Path.cwd() / "tests", staging / "tests",
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )

        def sudo_run(args, *, timeout=10):
            result = subprocess.run(
                [sudo, "-n", *args],
                capture_output=True, text=True, timeout=timeout,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            return result

        sudo_run(["chown", "-R", "root:root", str(staging)])
        sudo_run(["chown", "root:root", str(root)])
        sudo_run(["chown", "root:root", str(config_dir)])
        sudo_run(["chmod", "0755", str(root), str(staging), str(config_dir)])
        source_temporary = tempfile.TemporaryDirectory(prefix="e09-supervisor-config-src-")
        source_dir = Path(source_temporary.name)
        
        def cleanup():
            subprocess.run(
                [sudo, "-n", "rm", "-rf", str(root)],
                capture_output=True, text=True, timeout=15,
            )
            temporary.cleanup()
            source_temporary.cleanup()
        self.addCleanup(cleanup)
        service_ids = ("e09-authority", "e09-verifier", "e12a6-writer")
        socket_modes = {
            "e09-authority": 0o2710,
            "e09-verifier": 0o710,
            "e12a6-writer": 0o700,
        }
        socket_paths = {}
        config_paths = {}
        for service_id, identity in zip(service_ids, identities):
            parent = root / f"socket-{service_id}"
            socket_path = parent / "service.sock"
            socket_modes[service_id]
            sudo_run([
                "install", "-d", "-o", str(identity.pw_uid), "-g", str(identity.pw_gid),
                "-m", format(socket_modes[service_id], "04o"), str(parent),
            ])
            socket_paths[service_id] = socket_path

        def write_configuration(*, fail_service=None):
            services = []
            for service_id, identity in zip(service_ids, identities):
                parent_mode = socket_modes[service_id]
                socket_gid = None if service_id == "e12a6-writer" else identity.pw_gid
                factory_config = {
                    "service_id": service_id,
                    "socket_path": str(socket_paths[service_id]),
                    "socket_parent_mode": parent_mode,
                    "socket_gid": socket_gid,
                    "health_probe_uids": [0],
                    "fail_start": service_id == fail_service,
                }
                config = {
                    "schema_version": 1,
                    "service_id": service_id,
                    "expected_uid": identity.pw_uid,
                    "expected_gid": identity.pw_gid,
                    "factory": "tests.service_supervisor_fixtures:make_fake_runtime",
                    "factory_config": factory_config,
                }
                config_source = source_dir / f"{service_id}.json"
                config_source.write_text(json.dumps(config, sort_keys=True) + "\n", encoding="utf-8")
                config_path = config_dir / f"{service_id}.json"
                sudo_run(["install", "-o", "root", "-g", str(identity.pw_gid),
                          "-m", "0640", str(config_source), str(config_path)])
                config_paths[service_id] = config_path
                services.append({
                    "service_id": service_id,
                    "uid": identity.pw_uid,
                    "gid": identity.pw_gid,
                    "supplementary_gids": [],
                    "working_directory": str(staging),
                    "config_path": str(config_path),
                    "socket_path": str(socket_paths[service_id]),
                    "startup_timeout_seconds": 10,
                    "shutdown_timeout_seconds": 10,
                })
            manifest_source = source_dir / "services.json"
            manifest_source.write_text(json.dumps({
                "schema_version": 1,
                "services": services,
            }, sort_keys=True) + "\n", encoding="utf-8")
            manifest = config_dir / "services.json"
            sudo_run(["install", "-o", "root", "-g", "root", "-m", "0640",
                      str(manifest_source), str(manifest)])
            return manifest

        def launch_supervisor(manifest):
            return subprocess.Popen(
                [
                    sudo, "-n", "-u", "root", "--",
                    sys.executable, "-m", "prototype.e09_service_supervisor",
                    "--manifest", str(manifest),
                ],
                cwd=staging,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )

        manifest = write_configuration()
        process = launch_supervisor(manifest)
        try:
            deadline = time.monotonic() + 30
            observed = []
            supervisor_ready = None
            while time.monotonic() < deadline and supervisor_ready is None:
                ready, _, _ = select.select(
                    [process.stdout], [], [], min(0.25, deadline - time.monotonic())
                )
                if not ready:
                    if process.poll() is not None:
                        break
                    continue
                line = process.stdout.readline()
                if not line:
                    break
                observed.append(line.rstrip())
                try:
                    envelope = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(envelope, dict) and envelope.get("event") in {
                    "READY", "SUPERVISOR_FAILED",
                }:
                    supervisor_ready = envelope
            self.assertEqual(
                supervisor_ready,
                {"event": "READY", "services": list(service_ids)},
                f"supervisor readiness/failure output: {observed!r}",
            )
            for service_id in service_ids:
                sudo_run(["test", "-S", str(socket_paths[service_id])])
            process.send_signal(signal.SIGTERM)
            output, _ = process.communicate(timeout=30)
            self.assertEqual(process.returncode, 0, output)
            self.assertIn('"event":"STOPPED"', output)
            for service_id in service_ids:
                sudo_run(["test", "!", "-S", str(socket_paths[service_id])])
        finally:
            if process.poll() is None:
                process.kill()
                process.wait(timeout=5)

        # A Verifier startup failure must roll back the already-ready Authority
        # without starting the Writer or leaving an owned socket behind.
        manifest = write_configuration(fail_service="e09-verifier")
        failed = launch_supervisor(manifest)
        output, _ = failed.communicate(timeout=30)
        self.assertEqual(failed.returncode, 1, output)
        self.assertIn("SUPERVISOR_FAILED", output)
        for service_id in service_ids:
            sudo_run(["test", "!", "-S", str(socket_paths[service_id])])


class SystemdReadinessNotificationTests(unittest.TestCase):
    def test_ready_notification_uses_systemd_abstract_unix_datagram(self):
        from prototype.e09_service_supervisor import _systemd_notify

        receiver = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        address = "\x00zhouyi-ai-notify-" + str(os.getpid())
        receiver.bind(address)
        receiver.settimeout(2)
        prior = os.environ.get("NOTIFY_SOCKET")
        os.environ["NOTIFY_SOCKET"] = "@" + address[1:]
        try:
            self.assertTrue(_systemd_notify("READY=1\nSTATUS=all services ready"))
            self.assertEqual(
                receiver.recv(4096),
                b"READY=1\nSTATUS=all services ready",
            )
        finally:
            if prior is None:
                os.environ.pop("NOTIFY_SOCKET", None)
            else:
                os.environ["NOTIFY_SOCKET"] = prior
            receiver.close()

    def test_systemd_unit_waits_for_readiness_and_never_forces_kill(self):
        unit = Path("deploy/systemd/zhouyi-ai-e09-stack.service").read_text(encoding="utf-8")
        for contract in (
            "Type=notify",
            "NotifyAccess=main",
            "KillMode=mixed",
            "TimeoutStopSec=infinity",
            "SendSIGKILL=no",
            "ProtectSystem=strict",
            "NoNewPrivileges=true",
        ):
            self.assertIn(contract, unit)

if __name__ == "__main__":
    unittest.main()


class DependencyOrderedDrainFailureTests(unittest.TestCase):
    class _Process:
        def __init__(self, *, fail_drain=False):
            self.fail_drain = fail_drain
            self.signals = []

        def poll(self):
            return None

        def send_signal(self, signum):
            self.signals.append(signum)

        def wait(self, timeout=None):
            if self.fail_drain:
                raise subprocess.TimeoutExpired(cmd="fake-service", timeout=timeout)
            return 0

    @staticmethod
    def _supervisor_with_running_services():
        from types import SimpleNamespace
        from prototype.e09_service_supervisor import (
            E09SharedServiceSupervisor, RunningService,
        )

        names = ("e09-authority", "e09-verifier", "e12a6-writer")
        specs = tuple(
            SimpleNamespace(service_id=name, uid=10001 + index)
            for index, name in enumerate(names)
        )
        supervisor = E09SharedServiceSupervisor(specs)
        running = []
        processes = {}
        for name in names:
            process = DependencyOrderedDrainFailureTests._Process(
                fail_drain=(name == "e12a6-writer")
            )
            processes[name] = process
            running.append(RunningService(
                spec=SimpleNamespace(service_id=name, shutdown_timeout=0.1),
                process=process,
            ))
        supervisor._running = running
        return supervisor, processes

    def test_stop_all_does_not_stop_dependencies_when_writer_drain_times_out(self):
        supervisor, processes = self._supervisor_with_running_services()

        with self.assertRaisesRegex(Exception, "did not drain"):
            supervisor.stop_all()

        self.assertEqual(processes["e12a6-writer"].signals, [signal.SIGTERM])
        self.assertEqual(processes["e09-verifier"].signals, [])
        self.assertEqual(processes["e09-authority"].signals, [])
        self.assertEqual(
            [item.spec.service_id for item in supervisor.running_services],
            ["e09-authority", "e09-verifier", "e12a6-writer"],
        )

    def test_startup_rollback_does_not_cross_failed_writer_drain(self):
        supervisor, processes = self._supervisor_with_running_services()

        errors = supervisor._rollback_started()

        self.assertEqual(len(errors), 1)
        self.assertEqual(processes["e12a6-writer"].signals, [signal.SIGTERM])
        self.assertEqual(processes["e09-verifier"].signals, [])
        self.assertEqual(processes["e09-authority"].signals, [])


class ProtectedDirectoryAncestorTests(unittest.TestCase):
    def test_group_writable_ancestor_is_rejected(self):
        from prototype.e09_service_supervisor import (
            DeploymentSupervisorError, _check_trusted_directory_chain,
        )

        with tempfile.TemporaryDirectory(prefix="e09-unsafe-parent-") as temporary:
            ancestor = Path(temporary) / "replaceable"
            leaf = ancestor / "service"
            ancestor.mkdir()
            leaf.mkdir()
            ancestor.chmod(0o777)
            try:
                with self.assertRaisesRegex(
                    DeploymentSupervisorError, "group/world writable"
                ):
                    _check_trusted_directory_chain(leaf, label="test path")
            finally:
                ancestor.chmod(0o700)

    def test_root_sticky_temp_ancestor_is_allowed(self):
        from prototype.e09_service_supervisor import _check_trusted_directory_chain

        with tempfile.TemporaryDirectory(prefix="e09-safe-sticky-parent-") as temporary:
            _check_trusted_directory_chain(Path(temporary), label="test path")
