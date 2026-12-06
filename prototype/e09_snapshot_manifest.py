"""Signed E09 snapshot manifests with an external monotonic commit checkpoint.

A signature alone does not prevent rollback. The verifier therefore accepts a
snapshot only when its exact immutable snapshot/manifest pair is selected by an
independently durable compare-and-swap checkpoint.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import sqlite3
import stat
import tempfile
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from types import MappingProxyType
from typing import Callable, Mapping, Protocol

from prototype.shared_evidence_protocol import canonical_json


MANIFEST_FORMAT = "zhouyi-ai.e09-snapshot-manifest"
MANIFEST_SCHEMA_VERSION = 1
SIGNATURE_ALGORITHM = "Ed25519"
_MAX_MANIFEST_BYTES = 1024 * 1024
_PUBLICATION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

_UNSIGNED_FIELDS = frozenset({
    "format", "schema_version", "generation", "publication_id",
    "snapshot_filename", "snapshot_size", "snapshot_sha256",
    "journal_mode", "event_high_water_marks", "published_at",
    "signer_issuer_id", "signer_key_id", "signer_key_epoch",
    "signature_algorithm",
})
_MANIFEST_FIELDS = _UNSIGNED_FIELDS | {"signature"}
_SIGNATURE_DOMAIN = b"zhouyi-ai:e09-snapshot-manifest:v1\x00"


def _manifest_signing_bytes(unsigned_manifest: dict) -> bytes:
    """Return canonical, domain-separated bytes for snapshot signatures."""
    if not isinstance(unsigned_manifest, dict) or set(unsigned_manifest) != _UNSIGNED_FIELDS:
        raise SnapshotManifestError("snapshot signing payload has an invalid closed schema")
    return _SIGNATURE_DOMAIN + canonical_json(unsigned_manifest).encode("utf-8")


class SnapshotManifestError(RuntimeError):
    """A signed snapshot could not be committed or safely verified."""


@dataclass(frozen=True)
class SnapshotCheckpoint:
    """Value stored by an external, durable monotonic checkpoint service.

    event_high_water_marks is a sorted immutable tuple of (episode_id,
    sequence_no) pairs. A production implementation must persist this value
    outside the snapshot/manifest rollback domain.
    """

    generation: int
    publication_id: str
    snapshot_filename: str
    snapshot_sha256: str
    manifest_filename: str
    manifest_sha256: str
    event_high_water_marks: tuple[tuple[str, int], ...]

    def as_dict(self) -> dict:
        return {
            "generation": self.generation,
            "publication_id": self.publication_id,
            "snapshot_filename": self.snapshot_filename,
            "snapshot_sha256": self.snapshot_sha256,
            "manifest_filename": self.manifest_filename,
            "manifest_sha256": self.manifest_sha256,
            "event_high_water_marks": {
                episode_id: sequence_no
                for episode_id, sequence_no in self.event_high_water_marks
            },
        }

    @classmethod
    def from_dict(cls, value: dict) -> "SnapshotCheckpoint":
        if not isinstance(value, dict) or set(value) != {
            "generation", "publication_id", "snapshot_filename",
            "snapshot_sha256", "manifest_filename", "manifest_sha256",
            "event_high_water_marks",
        }:
            raise SnapshotManifestError("checkpoint has an invalid closed schema")
        marks = value["event_high_water_marks"]
        if (not isinstance(marks, dict)
                or any(not isinstance(k, str) or not k or type(v) is not int or v < 0
                       for k, v in marks.items())):
            raise SnapshotManifestError("checkpoint high-water marks must be a valid object")
        return cls(
            generation=value["generation"],
            publication_id=value["publication_id"],
            snapshot_filename=value["snapshot_filename"],
            snapshot_sha256=value["snapshot_sha256"],
            manifest_filename=value["manifest_filename"],
            manifest_sha256=value["manifest_sha256"],
            event_high_water_marks=tuple(sorted(marks.items())),
        )


class SnapshotCheckpointStore(Protocol):
    """External anti-rollback anchor with durable monotonic CAS semantics."""

    def read_committed(self) -> SnapshotCheckpoint | None:
        """Return the only committed pair, or None before first publication."""

    def compare_and_swap(
        self, expected_generation: int, new_checkpoint: SnapshotCheckpoint,
    ) -> bool:
        """Atomically advance one generation without reducing any episode high-water mark.

        Implementations must durably enforce both the generation CAS and
        non-decreasing per-episode sequence high-water marks. A process-local
        lock or a checkpoint stored in the snapshot rollback domain is not enough.
        """


class SnapshotManifestEd25519Keyring:
    """Immutable (issuer, key ID, epoch) trust set for signed snapshot manifests.

    Rotation adds a new key identity; revocation explicitly removes trust from
    an exact key epoch. Private key material is never accepted or stored here.
    """

    def __init__(
        self,
        public_keys: Mapping[tuple[str, str, int], bytes],
        *,
        revoked_keys: tuple[tuple[str, str, int], ...] = (),
    ) -> None:
        if not isinstance(public_keys, Mapping) or not public_keys:
            raise SnapshotManifestError("snapshot public_keys must be a non-empty mapping")
        normalized: dict[tuple[str, str, int], bytes] = {}
        for identity, raw_key in public_keys.items():
            if (not isinstance(identity, tuple) or len(identity) != 3
                    or any(not isinstance(item, str) or not item.strip() for item in identity[:2])
                    or type(identity[2]) is not int or identity[2] < 0):
                raise SnapshotManifestError("snapshot key identity must be (issuer, key ID, non-negative epoch)")
            if not isinstance(raw_key, bytes) or len(raw_key) != 32:
                raise SnapshotManifestError("snapshot Ed25519 public keys must contain exactly 32 bytes")
            normalized[identity] = bytes(raw_key)
        if not isinstance(revoked_keys, tuple):
            raise SnapshotManifestError("revoked snapshot keys must be a tuple")
        for identity in revoked_keys:
            if (not isinstance(identity, tuple) or len(identity) != 3
                    or any(not isinstance(item, str) or not item.strip() for item in identity[:2])
                    or type(identity[2]) is not int or identity[2] < 0):
                raise SnapshotManifestError("revoked snapshot key identity is malformed")
        if len(set(revoked_keys)) != len(revoked_keys):
            raise SnapshotManifestError("revoked snapshot keys must be unique")
        if not set(revoked_keys).issubset(normalized):
            raise SnapshotManifestError("revoked snapshot keys must exist in the configured trust set")
        self._public_keys = MappingProxyType(normalized)
        self._revoked = frozenset(revoked_keys)
        trust_manifest = {
            "algorithm": SIGNATURE_ALGORITHM,
            "keys": [
                {
                    "issuer_id": issuer,
                    "key_id": key_id,
                    "key_epoch": epoch,
                    "public_key_sha256": hashlib.sha256(raw).hexdigest(),
                }
                for (issuer, key_id, epoch), raw in sorted(normalized.items())
            ],
            "revoked_keys": [
                {"issuer_id": issuer, "key_id": key_id, "key_epoch": epoch}
                for issuer, key_id, epoch in sorted(self._revoked)
            ],
        }
        self.verifier_id = "e09-snapshot-ed25519-keyring-v1:" + hashlib.sha256(
            canonical_json(trust_manifest).encode("utf-8")
        ).hexdigest()

    def verify(self, issuer_id: str, algorithm: str, message: bytes, signature: str) -> bool:
        """Verify an authenticated key ID/epoch from the domain-separated message."""
        if (algorithm != SIGNATURE_ALGORITHM or not isinstance(issuer_id, str)
                or not isinstance(message, bytes) or len(message) > _MAX_MANIFEST_BYTES + len(_SIGNATURE_DOMAIN)
                or not message.startswith(_SIGNATURE_DOMAIN) or not isinstance(signature, str)
                or len(signature) > 128):
            return False
        try:
            unsigned_raw = message[len(_SIGNATURE_DOMAIN):]
            unsigned = json.loads(unsigned_raw.decode("utf-8"))
            if (not isinstance(unsigned, dict) or set(unsigned) != _UNSIGNED_FIELDS
                    or canonical_json(unsigned).encode("utf-8") != unsigned_raw
                    or unsigned.get("format") != MANIFEST_FORMAT
                    or type(unsigned.get("schema_version")) is not int
                    or unsigned["schema_version"] != MANIFEST_SCHEMA_VERSION
                    or unsigned.get("signature_algorithm") != SIGNATURE_ALGORITHM
                    or unsigned.get("signer_issuer_id") != issuer_id):
                return False
            key_id = unsigned.get("signer_key_id")
            key_epoch = unsigned.get("signer_key_epoch")
            if (not isinstance(key_id, str) or not key_id.strip()
                    or type(key_epoch) is not int or key_epoch < 0):
                return False
            identity = (issuer_id, key_id, key_epoch)
            if identity in self._revoked:
                return False
            raw_key = self._public_keys.get(identity)
            if raw_key is None:
                return False
            from cryptography.exceptions import InvalidSignature
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
            signature_bytes = base64.b64decode(signature, validate=True)
            Ed25519PublicKey.from_public_bytes(raw_key).verify(signature_bytes, message)
            return True
        except Exception:
            return False

    def __call__(self, issuer_id: str, algorithm: str, message: bytes, signature: str) -> bool:
        return self.verify(issuer_id, algorithm, message, signature)


class SnapshotSigner(Protocol):
    def sign(self, issuer_id: str, message: bytes) -> str:
        """Return a Base64 Ed25519 signature from an external signer."""


def _publication_names(generation: int, publication_id: str) -> tuple[str, str]:
    if type(generation) is not int or generation < 1:
        raise SnapshotManifestError("snapshot generation must be a positive integer")
    if (not isinstance(publication_id, str)
            or not _PUBLICATION_ID_RE.fullmatch(publication_id)):
        raise SnapshotManifestError("publication_id is not a safe filename token")
    stem = f"e09-snapshot-g{generation}-{publication_id}"
    return f"{stem}.sqlite3", f"{stem}.manifest.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_high_water_marks(snapshot_path: Path) -> dict[str, int]:
    if snapshot_path.is_symlink() or not snapshot_path.is_file():
        raise SnapshotManifestError("snapshot must be an existing regular file")
    for suffix in ("-wal", "-shm"):
        if Path(str(snapshot_path) + suffix).exists():
            raise SnapshotManifestError("snapshot must not have SQLite WAL/SHM sidecars")
    connection = None
    try:
        connection = sqlite3.connect(
            snapshot_path.resolve(strict=True).as_uri() + "?mode=ro&immutable=1",
            uri=True,
        )
        connection.execute("PRAGMA query_only=ON")
        integrity = connection.execute("PRAGMA quick_check").fetchone()
        if integrity is None or integrity[0] != "ok":
            raise SnapshotManifestError("snapshot database integrity check failed")
        journal = connection.execute("PRAGMA journal_mode").fetchone()
        if journal is None or str(journal[0]).upper() != "DELETE":
            raise SnapshotManifestError("snapshot database must use standalone DELETE journal mode")
        tables = {
            row[0] for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "events" not in tables:
            raise SnapshotManifestError("snapshot database lacks the events table")
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(events)").fetchall()
        }
        if not {"episode_id", "sequence_no"}.issubset(columns):
            raise SnapshotManifestError("snapshot events table lacks sequence high-water fields")
        rows = connection.execute(
            "SELECT episode_id, MAX(sequence_no) FROM events "
            "GROUP BY episode_id ORDER BY episode_id"
        ).fetchall()
        marks: dict[str, int] = {}
        for episode_id, sequence_no in rows:
            if (not isinstance(episode_id, str) or not episode_id
                    or type(sequence_no) is not int or sequence_no < 0):
                raise SnapshotManifestError("snapshot contains an invalid event high-water mark")
            marks[episode_id] = sequence_no
        return marks
    except SnapshotManifestError:
        raise
    except (OSError, sqlite3.Error) as exc:
        raise SnapshotManifestError("unable to inspect snapshot database") from exc
    finally:
        if connection is not None:
            connection.close()


def _validate_checkpoint(checkpoint: SnapshotCheckpoint) -> None:
    if not isinstance(checkpoint, SnapshotCheckpoint):
        raise SnapshotManifestError("checkpoint backend returned an unsupported value")
    expected_snapshot, expected_manifest = _publication_names(
        checkpoint.generation, checkpoint.publication_id
    )
    if checkpoint.snapshot_filename != expected_snapshot:
        raise SnapshotManifestError("checkpoint snapshot filename does not match its generation")
    if checkpoint.manifest_filename != expected_manifest:
        raise SnapshotManifestError("checkpoint manifest filename does not match its generation")
    if (not isinstance(checkpoint.snapshot_sha256, str)
            or not _SHA256_RE.fullmatch(checkpoint.snapshot_sha256)):
        raise SnapshotManifestError("checkpoint snapshot digest is invalid")
    if (not isinstance(checkpoint.manifest_sha256, str)
            or not _SHA256_RE.fullmatch(checkpoint.manifest_sha256)):
        raise SnapshotManifestError("checkpoint manifest digest is invalid")
    if not isinstance(checkpoint.event_high_water_marks, tuple):
        raise SnapshotManifestError("checkpoint high-water marks must be a sorted tuple")
    seen: set[str] = set()
    previous_episode: str | None = None
    for item in checkpoint.event_high_water_marks:
        if (not isinstance(item, tuple) or len(item) != 2
                or not isinstance(item[0], str) or not item[0]
                or type(item[1]) is not int or item[1] < 0 or item[0] in seen
                or (previous_episode is not None and item[0] <= previous_episode)):
            raise SnapshotManifestError("checkpoint high-water marks are malformed or unsorted")
        seen.add(item[0])
        previous_episode = item[0]


def _validate_monotonic_high_water_marks(
    previous: tuple[tuple[str, int], ...],
    current: dict[str, int],
) -> None:
    """Reject a new snapshot that loses or rewinds committed episode history."""
    for episode_id, prior_sequence in previous:
        next_sequence = current.get(episode_id)
        if next_sequence is None:
            raise SnapshotManifestError(
                f"snapshot event high-water marks dropped committed episode {episode_id!r}"
            )
        if next_sequence < prior_sequence:
            raise SnapshotManifestError(
                f"snapshot event high-water mark regressed for episode {episode_id!r}"
            )


class SQLiteSnapshotCheckpointStore:
    """Durable SQLite CAS adapter for a separately provisioned checkpoint volume.

    The database file is deliberately separate from the immutable snapshot
    publication directory. Deployments must place it on storage with an
    independent rollback/restore policy; a local SQLite file cannot protect
    itself if its own storage volume is rolled back.
    """

    _TABLE = "e09_snapshot_checkpoint"

    def __init__(
        self,
        database_path: str | Path,
        *,
        read_only: bool = False,
        timeout: float = 10.0,
        database_mode: int = 0o600,
    ) -> None:
        path = Path(database_path)
        if not path.is_absolute():
            raise SnapshotManifestError("checkpoint database path must be absolute")
        if type(read_only) is not bool:
            raise SnapshotManifestError("checkpoint read_only flag must be bool")
        if (isinstance(timeout, bool) or not isinstance(timeout, (int, float))
                or timeout <= 0 or timeout > 120):
            raise SnapshotManifestError("checkpoint SQLite timeout must be in (0, 120]")
        if database_mode not in (0o600, 0o640):
            raise SnapshotManifestError("checkpoint database mode must be 0600 or 0640")
        try:
            parent_info = path.parent.lstat()
        except OSError as exc:
            raise SnapshotManifestError("checkpoint database parent is unavailable") from exc
        if stat.S_ISLNK(parent_info.st_mode) or not stat.S_ISDIR(parent_info.st_mode):
            raise SnapshotManifestError("checkpoint database parent must be a real directory")
        if parent_info.st_mode & 0o022:
            raise SnapshotManifestError("checkpoint database parent must not be group/world writable")
        if not read_only and parent_info.st_uid != os.geteuid():
            raise SnapshotManifestError("writable checkpoint database parent must be owned by its service process")
        if path.is_symlink():
            raise SnapshotManifestError("checkpoint database must not be a symlink")
        self._path = path
        self._read_only = read_only
        self._timeout = float(timeout)
        self._database_mode = database_mode
        if read_only:
            self._validate_existing_database(require_owner_write=False)
        else:
            self._initialize()

    @property
    def database_path(self) -> Path:
        """Absolute path used by publication/verifier boundary checks."""
        return self._path

    def _validate_existing_database(self, *, require_owner_write: bool) -> None:
        try:
            parent_info = self._path.parent.lstat()
            info = self._path.lstat()
        except OSError as exc:
            raise SnapshotManifestError("checkpoint database or parent directory is unavailable") from exc
        if (stat.S_ISLNK(parent_info.st_mode) or not stat.S_ISDIR(parent_info.st_mode)
                or parent_info.st_mode & 0o022):
            raise SnapshotManifestError("checkpoint database parent must be a protected real directory")
        if require_owner_write and parent_info.st_uid != os.geteuid():
            raise SnapshotManifestError("writable checkpoint database parent must be owned by its service process")
        if stat.S_ISLNK(info.st_mode) or not stat.S_ISREG(info.st_mode):
            raise SnapshotManifestError("checkpoint database must be a regular non-symlink file")
        if info.st_uid != parent_info.st_uid:
            raise SnapshotManifestError("checkpoint database owner must match its parent directory owner")
        mode = stat.S_IMODE(info.st_mode)
        if mode not in (0o600, 0o640):
            raise SnapshotManifestError("checkpoint database mode must be 0600 or 0640 (reader group is read-only)")
        if require_owner_write and info.st_uid != os.geteuid():
            raise SnapshotManifestError("writable checkpoint database must be owned by its service process")

    def _connect(self) -> sqlite3.Connection:
        if self._path.is_symlink():
            raise SnapshotManifestError("checkpoint database must not be a symlink")
        self._validate_existing_database(require_owner_write=not self._read_only)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(str(self._path) + suffix)
            if sidecar.exists() or sidecar.is_symlink():
                raise SnapshotManifestError("checkpoint database must not have WAL/SHM sidecars")
        if self._read_only:
            uri = self._path.as_uri() + "?mode=ro"
            connection = sqlite3.connect(
                uri, uri=True, timeout=self._timeout, isolation_level=None,
            )
            connection.execute("PRAGMA query_only=ON")
        else:
            connection = sqlite3.connect(
                self._path, timeout=self._timeout, isolation_level=None,
            )
            connection.execute("PRAGMA synchronous=FULL")
        connection.execute(f"PRAGMA busy_timeout={int(self._timeout * 1000)}")
        connection.execute("PRAGMA trusted_schema=OFF")
        journal = connection.execute("PRAGMA journal_mode").fetchone()
        if journal is None or str(journal[0]).lower() != "delete":
            connection.close()
            raise SnapshotManifestError("checkpoint database must use DELETE journal mode")
        return connection

    def _initialize(self) -> None:
        existed = self._path.exists()
        if existed:
            self._validate_existing_database(require_owner_write=True)
        else:
            # Create the database with its restrictive mode before SQLite ever
            # opens it; do not leave a umask-dependent 0644 window.
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_CLOEXEC
            flags |= getattr(os, "O_NOFOLLOW", 0)
            fd = None
            try:
                fd = os.open(self._path, flags, self._database_mode)
                os.fchmod(fd, self._database_mode)
                os.fsync(fd)
            except OSError as exc:
                raise SnapshotManifestError("unable to securely create checkpoint database") from exc
            finally:
                if fd is not None:
                    os.close(fd)
            try:
                directory_fd = os.open(
                    self._path.parent,
                    os.O_RDONLY | getattr(os, "O_DIRECTORY", 0),
                )
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
            except OSError as exc:
                raise SnapshotManifestError("unable to durably provision checkpoint database") from exc

        connection = None
        try:
            connection = self._connect()
            connection.execute(
                "CREATE TABLE IF NOT EXISTS e09_snapshot_checkpoint ("
                "singleton INTEGER PRIMARY KEY CHECK(singleton = 1), "
                "checkpoint_json TEXT NOT NULL)"
            )
        except SnapshotManifestError:
            raise
        except sqlite3.Error as exc:
            raise SnapshotManifestError("unable to initialize external checkpoint database") from exc
        finally:
            if connection is not None:
                connection.close()
        self._validate_existing_database(require_owner_write=True)

    def read_committed(self) -> SnapshotCheckpoint | None:
        connection = None
        try:
            connection = self._connect()
            row = connection.execute(
                f"SELECT checkpoint_json FROM {self._TABLE} WHERE singleton = 1"
            ).fetchone()
            if row is None:
                return None
            value = json.loads(row[0])
            checkpoint = SnapshotCheckpoint.from_dict(value)
            _validate_checkpoint(checkpoint)
            return checkpoint
        except SnapshotManifestError:
            raise
        except (sqlite3.Error, TypeError, ValueError, json.JSONDecodeError) as exc:
            raise SnapshotManifestError("unable to read committed external checkpoint") from exc
        finally:
            if connection is not None:
                connection.close()

    def compare_and_swap(
        self,
        expected_generation: int,
        new_checkpoint: SnapshotCheckpoint,
    ) -> bool:
        if self._read_only:
            raise SnapshotManifestError("read-only checkpoint store cannot advance generations")
        if type(expected_generation) is not int or expected_generation < 0:
            raise SnapshotManifestError("expected checkpoint generation must be non-negative")
        _validate_checkpoint(new_checkpoint)
        if new_checkpoint.generation != expected_generation + 1:
            raise SnapshotManifestError("checkpoint generation must advance by exactly one")
        connection = None
        try:
            connection = self._connect()
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                f"SELECT checkpoint_json FROM {self._TABLE} WHERE singleton = 1"
            ).fetchone()
            current = None
            if row is not None:
                current = SnapshotCheckpoint.from_dict(json.loads(row[0]))
                _validate_checkpoint(current)
            current_generation = 0 if current is None else current.generation
            if current_generation != expected_generation:
                connection.execute("ROLLBACK")
                return False
            if current is not None:
                _validate_monotonic_high_water_marks(
                    current.event_high_water_marks,
                    dict(new_checkpoint.event_high_water_marks),
                )
            encoded = canonical_json(new_checkpoint.as_dict())
            connection.execute(
                f"INSERT INTO {self._TABLE}(singleton, checkpoint_json) VALUES(1, ?) "
                "ON CONFLICT(singleton) DO UPDATE SET checkpoint_json = excluded.checkpoint_json",
                (encoded,),
            )
            connection.execute("COMMIT")
            return True
        except SnapshotManifestError:
            if connection is not None and connection.in_transaction:
                connection.execute("ROLLBACK")
            raise
        except (sqlite3.Error, TypeError, ValueError, json.JSONDecodeError) as exc:
            if connection is not None and connection.in_transaction:
                connection.execute("ROLLBACK")
            raise SnapshotManifestError("durable checkpoint compare-and-swap failed") from exc
        finally:
            if connection is not None:
                connection.close()


def _ensure_checkpoint_store_outside_publication_directory(
    checkpoint_store: SnapshotCheckpointStore,
    publication_directory: Path,
) -> None:
    """Keep the durable checkpoint file outside snapshot/manifest rollback files."""
    database_path = getattr(checkpoint_store, "database_path", None)
    if database_path is None:
        return
    try:
        checkpoint_path = Path(database_path).resolve(strict=False)
        publication_root = publication_directory.resolve(strict=True)
    except OSError as exc:
        raise SnapshotManifestError("checkpoint or publication directory is unavailable") from exc
    if checkpoint_path == publication_root or publication_root in checkpoint_path.parents:
        raise SnapshotManifestError(
            "checkpoint database must be outside the snapshot publication directory"
        )


def publish_snapshot_manifest(
    *,
    snapshot_path: str | Path,
    manifest_directory: str | Path,
    generation: int,
    publication_id: str,
    signer_issuer_id: str,
    signer_key_id: str,
    signer_key_epoch: int,
    signer: SnapshotSigner,
    checkpoint_store: SnapshotCheckpointStore,
    reader_gid: int,
) -> SnapshotCheckpoint:
    """Write an immutable signed manifest, then advance the external checkpoint.

    The snapshot itself must already have been published under its immutable,
    generation-specific filename. A failed CAS leaves an uncommitted orphan
    pair; it never rolls back or overwrites the previous committed pair.
    """
    snapshot_path = Path(snapshot_path)
    manifest_directory = Path(manifest_directory)
    snapshot_name, manifest_name = _publication_names(generation, publication_id)
    if snapshot_path.name != snapshot_name:
        raise SnapshotManifestError("snapshot path must use its immutable generation filename")
    if (not manifest_directory.is_absolute() or not snapshot_path.is_absolute()
            or manifest_directory.resolve(strict=True) != snapshot_path.parent.resolve(strict=True)):
        raise SnapshotManifestError("snapshot and manifest must share an existing publication directory")
    _ensure_checkpoint_store_outside_publication_directory(
        checkpoint_store, manifest_directory,
    )
    if type(reader_gid) is not int or reader_gid < 0:
        raise SnapshotManifestError("reader_gid must be a non-negative integer")
    if (not isinstance(signer_issuer_id, str) or not signer_issuer_id.strip()
            or not isinstance(signer_key_id, str) or not signer_key_id.strip()
            or type(signer_key_epoch) is not int or signer_key_epoch < 0):
        raise SnapshotManifestError("snapshot signer identity and key epoch are required")
    if not callable(getattr(signer, "sign", None)):
        raise SnapshotManifestError("snapshot signer must implement sign")
    if not callable(getattr(checkpoint_store, "read_committed", None)) or not callable(
        getattr(checkpoint_store, "compare_and_swap", None)
    ):
        raise SnapshotManifestError("checkpoint store must implement durable read and compare-and-swap")

    try:
        current = checkpoint_store.read_committed()
    except Exception as exc:
        raise SnapshotManifestError("external monotonic checkpoint is unavailable") from exc
    expected_generation = 0
    previous_high_water_marks: tuple[tuple[str, int], ...] = ()
    if current is not None:
        _validate_checkpoint(current)
        expected_generation = current.generation
        previous_high_water_marks = current.event_high_water_marks
    if generation != expected_generation + 1:
        raise SnapshotManifestError("new snapshot generation must advance the committed generation by exactly one")

    if snapshot_path.is_symlink() or not snapshot_path.is_file():
        raise SnapshotManifestError("immutable snapshot file is unavailable")
    manifest_path = manifest_directory / manifest_name
    if manifest_path.exists() or manifest_path.is_symlink():
        raise SnapshotManifestError("refusing to overwrite an existing snapshot manifest")
    marks = _read_high_water_marks(snapshot_path)
    _validate_monotonic_high_water_marks(previous_high_water_marks, marks)
    unsigned = {
        "format": MANIFEST_FORMAT,
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "generation": generation,
        "publication_id": publication_id,
        "snapshot_filename": snapshot_name,
        "snapshot_size": snapshot_path.stat().st_size,
        "snapshot_sha256": _sha256_file(snapshot_path),
        "journal_mode": "DELETE",
        "event_high_water_marks": marks,
        "published_at": datetime.now(timezone.utc).isoformat(),
        "signer_issuer_id": signer_issuer_id,
        "signer_key_id": signer_key_id,
        "signer_key_epoch": signer_key_epoch,
        "signature_algorithm": SIGNATURE_ALGORITHM,
    }
    signing_bytes = _manifest_signing_bytes(unsigned)
    try:
        signature = signer.sign(signer_issuer_id, signing_bytes)
    except Exception as exc:
        raise SnapshotManifestError("snapshot manifest signing failed") from exc
    if not isinstance(signature, str) or not signature.strip():
        raise SnapshotManifestError("snapshot signer returned an empty signature")
    manifest_bytes = (canonical_json({**unsigned, "signature": signature}) + "\n").encode("utf-8")
    if len(manifest_bytes) > _MAX_MANIFEST_BYTES:
        raise SnapshotManifestError("snapshot manifest exceeds the size limit")

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{manifest_name}.", suffix=".tmp", dir=manifest_directory
    )
    temporary = Path(temporary_name)
    try:
        os.fchown(fd, -1, reader_gid)
        os.fchmod(fd, 0o440)
        with os.fdopen(fd, "wb", closefd=True) as handle:
            handle.write(manifest_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, manifest_path, follow_symlinks=False)
        temporary.unlink()
        directory_fd = os.open(
            manifest_directory,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
        )
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)
    except FileExistsError as exc:
        raise SnapshotManifestError("refusing to overwrite an existing snapshot manifest") from exc
    except OSError as exc:
        raise SnapshotManifestError("unable to durably publish snapshot manifest") from exc
    finally:
        try:
            temporary.unlink(missing_ok=True)
        except OSError:
            pass

    checkpoint = SnapshotCheckpoint(
        generation=generation,
        publication_id=publication_id,
        snapshot_filename=snapshot_name,
        snapshot_sha256=unsigned["snapshot_sha256"],
        manifest_filename=manifest_name,
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        event_high_water_marks=tuple(sorted(marks.items())),
    )
    _validate_checkpoint(checkpoint)
    try:
        committed = checkpoint_store.compare_and_swap(expected_generation, checkpoint)
    except Exception as exc:
        raise SnapshotManifestError("external monotonic checkpoint advancement failed") from exc
    if committed is not True:
        raise SnapshotManifestError("snapshot pair was published but lost the checkpoint compare-and-swap")
    return checkpoint


class SignedSnapshotManifestVerifier:
    """Validate exact signed snapshot bytes against the external commit pointer."""

    def __init__(self, signature_verifier: Callable[[str, str, bytes, str], bool]) -> None:
        if not callable(signature_verifier):
            raise TypeError("snapshot signature_verifier must be callable")
        self._signature_verifier = signature_verifier

    def verify(
        self,
        *,
        snapshot_path: str | Path,
        manifest_path: str | Path,
        checkpoint_store: SnapshotCheckpointStore,
    ) -> SnapshotCheckpoint:
        snapshot_path = Path(snapshot_path)
        manifest_path = Path(manifest_path)
        try:
            if snapshot_path.parent.resolve(strict=True) != manifest_path.parent.resolve(strict=True):
                raise SnapshotManifestError(
                    "snapshot and manifest must be in the same publication directory"
                )
            _ensure_checkpoint_store_outside_publication_directory(
                checkpoint_store, snapshot_path.parent,
            )
        except OSError as exc:
            raise SnapshotManifestError("snapshot publication directory is unavailable") from exc
        try:
            checkpoint = checkpoint_store.read_committed()
        except Exception as exc:
            raise SnapshotManifestError("external monotonic checkpoint is unavailable") from exc
        if checkpoint is None:
            raise SnapshotManifestError("no committed snapshot checkpoint is available")
        _validate_checkpoint(checkpoint)
        if (snapshot_path.name != checkpoint.snapshot_filename
                or manifest_path.name != checkpoint.manifest_filename):
            raise SnapshotManifestError("configured snapshot pair is not selected by the committed checkpoint")
        if snapshot_path.is_symlink() or manifest_path.is_symlink():
            raise SnapshotManifestError("snapshot and manifest must not be symlinks")
        if not snapshot_path.is_file() or not manifest_path.is_file():
            raise SnapshotManifestError("committed snapshot or manifest is missing")
        try:
            raw = manifest_path.read_bytes()
        except OSError as exc:
            raise SnapshotManifestError("committed snapshot manifest is unavailable") from exc
        if len(raw) > _MAX_MANIFEST_BYTES:
            raise SnapshotManifestError("snapshot manifest exceeds the size limit")
        if hashlib.sha256(raw).hexdigest() != checkpoint.manifest_sha256:
            raise SnapshotManifestError("snapshot manifest digest differs from the committed checkpoint")
        try:
            manifest = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SnapshotManifestError("snapshot manifest is not valid UTF-8 JSON") from exc
        if not isinstance(manifest, dict) or set(manifest) != _MANIFEST_FIELDS:
            raise SnapshotManifestError("snapshot manifest has an invalid closed schema")
        if (canonical_json(manifest) + "\n").encode("utf-8") != raw:
            raise SnapshotManifestError("snapshot manifest is not canonically encoded")
        unsigned = {key: manifest[key] for key in _UNSIGNED_FIELDS}
        if (manifest["format"] != MANIFEST_FORMAT
                or type(manifest["schema_version"]) is not int
                or manifest["schema_version"] != MANIFEST_SCHEMA_VERSION):
            raise SnapshotManifestError("unsupported snapshot manifest format or version")
        if (type(manifest["generation"]) is not int
                or manifest["generation"] != checkpoint.generation
                or manifest["publication_id"] != checkpoint.publication_id):
            raise SnapshotManifestError("snapshot generation or publication identity differs from checkpoint")
        expected_snapshot, expected_manifest = _publication_names(
            checkpoint.generation, checkpoint.publication_id
        )
        if manifest["snapshot_filename"] != expected_snapshot or manifest_path.name != expected_manifest:
            raise SnapshotManifestError("snapshot manifest filenames do not match the committed generation")
        if manifest["snapshot_filename"] != checkpoint.snapshot_filename:
            raise SnapshotManifestError("snapshot filename differs from the committed checkpoint")
        if (manifest["snapshot_sha256"] != checkpoint.snapshot_sha256
                or not _SHA256_RE.fullmatch(str(manifest["snapshot_sha256"]))):
            raise SnapshotManifestError("snapshot digest differs from the committed checkpoint")
        if type(manifest["snapshot_size"]) is not int or manifest["snapshot_size"] <= 0:
            raise SnapshotManifestError("snapshot manifest byte size is invalid")
        if manifest["journal_mode"] != "DELETE":
            raise SnapshotManifestError("snapshot manifest must declare DELETE journal mode")
        if (not isinstance(manifest["event_high_water_marks"], dict)
                or any(not isinstance(k, str) or not k or type(v) is not int or v < 0
                       for k, v in manifest["event_high_water_marks"].items())):
            raise SnapshotManifestError("snapshot manifest high-water marks are malformed")
        marks = tuple(sorted(manifest["event_high_water_marks"].items()))
        if marks != checkpoint.event_high_water_marks:
            raise SnapshotManifestError("snapshot high-water marks differ from the committed checkpoint")
        try:
            published_at = datetime.fromisoformat(manifest["published_at"])
        except (TypeError, ValueError) as exc:
            raise SnapshotManifestError("snapshot manifest timestamp is invalid") from exc
        if published_at.tzinfo is None or published_at.utcoffset() is None:
            raise SnapshotManifestError("snapshot manifest timestamp must include a timezone")
        for field in ("signer_issuer_id", "signer_key_id"):
            if not isinstance(manifest[field], str) or not manifest[field].strip():
                raise SnapshotManifestError(f"snapshot manifest {field} is required")
        if type(manifest["signer_key_epoch"]) is not int or manifest["signer_key_epoch"] < 0:
            raise SnapshotManifestError("snapshot signer key epoch is invalid")
        if manifest["signature_algorithm"] != SIGNATURE_ALGORITHM:
            raise SnapshotManifestError("unsupported snapshot manifest signature algorithm")
        signature = manifest["signature"]
        if not isinstance(signature, str) or not signature.strip():
            raise SnapshotManifestError("snapshot manifest signature is missing")
        # Authenticate the bounded, closed-schema manifest before asking SQLite
        # to parse any database bytes supplied through the snapshot path.
        try:
            verified = self._signature_verifier(
                manifest["signer_issuer_id"], SIGNATURE_ALGORITHM,
                _manifest_signing_bytes(unsigned), signature,
            )
        except Exception as exc:
            raise SnapshotManifestError("snapshot manifest signature verification failed") from exc
        if verified is not True:
            raise SnapshotManifestError("snapshot manifest signer is untrusted, revoked, or signature-invalid")
        if _sha256_file(snapshot_path) != checkpoint.snapshot_sha256:
            raise SnapshotManifestError("snapshot bytes differ from the committed checkpoint")
        if snapshot_path.stat().st_size != manifest["snapshot_size"]:
            raise SnapshotManifestError("snapshot byte size differs from the signed manifest")
        actual_marks = _read_high_water_marks(snapshot_path)
        if actual_marks != manifest["event_high_water_marks"]:
            raise SnapshotManifestError("snapshot event high-water marks differ from the signed manifest")
        return checkpoint

@dataclass(frozen=True)
class SignedSnapshotPublication:
    """Result of a complete immutable snapshot + manifest + checkpoint publish."""

    snapshot_path: str
    manifest_path: str
    checkpoint: SnapshotCheckpoint
    event_count: int
    episode_count: int
    byte_size: int


def publish_signed_authority_snapshot(
    *,
    source_database_path: str | Path,
    publication_directory: str | Path,
    signer_issuer_id: str,
    signer_key_id: str,
    signer_key_epoch: int,
    signer: SnapshotSigner,
    checkpoint_store: SnapshotCheckpointStore,
    reader_gid: int,
    publication_id: str | None = None,
) -> SignedSnapshotPublication:
    """Publish an Authority DB snapshot end-to-end without replacing old generations.

    The destination is selected from the current external checkpoint generation.
    Snapshot and manifest are created under immutable, unique names first; only
    the final external checkpoint CAS makes the pair visible to Verifier.
    Uncommitted files are intentionally retained for operator inspection.
    """
    directory = Path(publication_directory)
    if not directory.is_absolute() or directory.is_symlink() or not directory.is_dir():
        raise SnapshotManifestError("snapshot publication directory must be an existing absolute directory")
    _ensure_checkpoint_store_outside_publication_directory(
        checkpoint_store, directory,
    )
    try:
        current = checkpoint_store.read_committed()
    except Exception as exc:
        raise SnapshotManifestError("external monotonic checkpoint is unavailable") from exc
    if current is None:
        generation = 1
    else:
        _validate_checkpoint(current)
        generation = current.generation + 1
    chosen_id = publication_id or uuid.uuid4().hex
    snapshot_name, _ = _publication_names(generation, chosen_id)
    snapshot_path = directory / snapshot_name
    if snapshot_path.exists() or snapshot_path.is_symlink():
        raise SnapshotManifestError("refusing to reuse an existing immutable snapshot generation")

    from prototype.e09_snapshot_publisher import SQLiteEvidenceSnapshotPublisher

    try:
        publication = SQLiteEvidenceSnapshotPublisher(
            source_database_path,
            snapshot_path,
            reader_gid=reader_gid,
            replace_existing=False,
        ).publish()
    except Exception as exc:
        if isinstance(exc, SnapshotManifestError):
            raise
        raise SnapshotManifestError("Authority SQLite snapshot publication failed") from exc

    checkpoint = publish_snapshot_manifest(
        snapshot_path=snapshot_path,
        manifest_directory=directory,
        generation=generation,
        publication_id=chosen_id,
        signer_issuer_id=signer_issuer_id,
        signer_key_id=signer_key_id,
        signer_key_epoch=signer_key_epoch,
        signer=signer,
        checkpoint_store=checkpoint_store,
        reader_gid=reader_gid,
    )
    return SignedSnapshotPublication(
        snapshot_path=str(snapshot_path),
        manifest_path=str(directory / checkpoint.manifest_filename),
        checkpoint=checkpoint,
        event_count=publication.event_count,
        episode_count=publication.episode_count,
        byte_size=publication.byte_size,
    )

