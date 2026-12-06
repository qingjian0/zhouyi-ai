"""Test-only runtime factories for shared E09 service-supervisor integration."""
from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import struct
import threading
import stat

from prototype.e09_authority_ipc import PROTOCOL_VERSION as AUTHORITY_VERSION
from prototype.e12a6_uds_writer_application import PROTOCOL_VERSION as WRITER_VERSION


class FakeReadinessRuntime:
    def __init__(self, config):
        self.service_id = config["service_id"]
        self.socket_path = Path(config["socket_path"])
        self.fail_start = config.get("fail_start", False)
        self._listener = None
        self._thread = None
        self._stop = threading.Event()
        self._inode = None

    def start(self):
        if self.fail_start:
            raise RuntimeError("intentional test startup failure")
        self._listener = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._listener.settimeout(0.1)
        self._listener.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600 if self.service_id == "e12a6-writer" else 0o660)
        info = self.socket_path.lstat()
        self._inode = (info.st_dev, info.st_ino)
        self._listener.listen(8)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()
        return self

    def _serve(self):
        while not self._stop.is_set():
            try:
                connection, _ = self._listener.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            with connection:
                try:
                    peer = struct.unpack("3i", connection.getsockopt(
                        socket.SOL_SOCKET, socket.SO_PEERCRED, struct.calcsize("3i")
                    ))
                    if peer[1] != 0:
                        response = {"ok": False, "error": "unauthorized test probe"}
                    else:
                        raw = bytearray()
                        while b"\\n" not in raw and len(raw) <= 4096:
                            chunk = connection.recv(4096 - len(raw))
                            if not chunk:
                                break
                            raw.extend(chunk)
                        request = json.loads(bytes(raw).split(b"\\n", 1)[0])
                        response = {"ok": True, "result": self._health_result(request)}
                    connection.sendall(json.dumps(response, separators=(",", ":")).encode() + b"\\n")
                except Exception:
                    try:
                        connection.sendall(b'{"ok":false,"error":"invalid"}\\n')
                    except OSError:
                        pass

    def _health_result(self, request):
        if self.service_id == "e09-authority":
            if request != {"protocol_version": AUTHORITY_VERSION, "operation": "health"}:
                raise ValueError("invalid Authority health request")
            return {
                "service": "e09-authority",
                "status": "ready",
                "protocol_version": AUTHORITY_VERSION,
            }
        if self.service_id == "e09-verifier":
            if request != {"operation": "health@1"}:
                raise ValueError("invalid Verifier health request")
            return {
                "service": "e09-verifier",
                "status": "ready",
                "protocol_version": "e09-verifier-ipc@1",
            }
        if request != {"version": WRITER_VERSION, "operation": "health"}:
            raise ValueError("invalid Writer health request")
        return {
            "service": "e12a6-writer",
            "status": "ready",
            "version": WRITER_VERSION,
        }

    def close(self):
        self._stop.set()
        listener, self._listener = self._listener, None
        if listener is not None:
            listener.close()
        if self._thread is not None:
            self._thread.join(timeout=2)
        if self._inode is not None:
            try:
                info = self.socket_path.lstat()
                if (info.st_dev, info.st_ino) == self._inode and stat.S_ISSOCK(info.st_mode):
                    self.socket_path.unlink()
            except FileNotFoundError:
                pass


def make_fake_runtime(config):
    return FakeReadinessRuntime(config)
