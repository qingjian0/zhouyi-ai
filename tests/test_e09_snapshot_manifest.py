import hashlib
import hmac
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from prototype.shared_evidence_protocol import SQLiteEvidenceStore

from prototype.e09_snapshot_manifest import (
    SnapshotCheckpoint,
    SnapshotManifestError,
    SnapshotManifestEd25519Keyring,
    SQLiteSnapshotCheckpointStore,
    _manifest_signing_bytes,
    SignedSnapshotManifestVerifier,
    publish_signed_authority_snapshot,
    publish_snapshot_manifest,
)


class MemoryCheckpointStore:
    def __init__(self):
        self.current = None
        self.force_conflict = False

    def read_committed(self):
        return self.current

    def compare_and_swap(self, expected_generation, new_checkpoint):
        current_generation = 0 if self.current is None else self.current.generation
        if self.force_conflict or current_generation != expected_generation:
            return False
        self.current = new_checkpoint
        return True


class TestSigner:
    def sign(self, issuer_id, message):
        return hashlib.sha256(issuer_id.encode("utf-8") + b"\0" + message).hexdigest()


def verify_signature(issuer_id, algorithm, message, signature):
    if algorithm != "Ed25519":
        return False
    expected = hashlib.sha256(issuer_id.encode("utf-8") + b"\0" + message).hexdigest()
    return hmac.compare_digest(expected, signature)


class SnapshotManifestTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.root.chmod(0o750)
        self.checkpoint_store = MemoryCheckpointStore()
        self.signer = TestSigner()
        self.verifier = SignedSnapshotManifestVerifier(verify_signature)

    def tearDown(self):
        self.tmp.cleanup()

    def create_snapshot(self, generation=1, publication_id="pub1", sequence_no=3):
        name = f"e09-snapshot-g{generation}-{publication_id}.sqlite3"
        path = self.root / name
        connection = sqlite3.connect(path)
        connection.execute(
            "CREATE TABLE events (episode_id TEXT NOT NULL, sequence_no INTEGER NOT NULL, "
            "PRIMARY KEY (episode_id, sequence_no))"
        )
        connection.executemany(
            "INSERT INTO events(episode_id, sequence_no) VALUES(?, ?)",
            [("episode-a", 1), ("episode-a", sequence_no), ("episode-b", 2)],
        )
        connection.execute("PRAGMA journal_mode=DELETE")
        connection.commit()
        connection.close()
        os.chmod(path, 0o440)
        return path

    def publish(self, generation=1, publication_id="pub1", sequence_no=3):
        snapshot = self.create_snapshot(generation, publication_id, sequence_no)
        checkpoint = publish_snapshot_manifest(
            snapshot_path=snapshot,
            manifest_directory=self.root,
            generation=generation,
            publication_id=publication_id,
            signer_issuer_id="authority-snapshot",
            signer_key_id="authority-ed25519-2026",
            signer_key_epoch=2,
            signer=self.signer,
            checkpoint_store=self.checkpoint_store,
            reader_gid=os.getegid(),
        )
        manifest = self.root / checkpoint.manifest_filename
        return snapshot, manifest, checkpoint

    def _checkpoint(self, generation, publication_id, marks):
        return SnapshotCheckpoint(
            generation=generation,
            publication_id=publication_id,
            snapshot_filename=f"e09-snapshot-g{generation}-{publication_id}.sqlite3",
            snapshot_sha256="a" * 64,
            manifest_filename=f"e09-snapshot-g{generation}-{publication_id}.manifest.json",
            manifest_sha256="b" * 64,
            event_high_water_marks=tuple(sorted(marks.items())),
        )

    def test_writable_checkpoint_store_requires_service_owned_parent(self):
        directory = self.root / "foreign-owner-parent"
        directory.mkdir(mode=0o700)
        with patch(
            "prototype.e09_snapshot_manifest.os.geteuid",
            return_value=os.geteuid() + 100000,
        ):
            with self.assertRaisesRegex(
                SnapshotManifestError, "parent must be owned by its service process"
            ):
                SQLiteSnapshotCheckpointStore(directory / "checkpoint.sqlite3")
        self.assertFalse((directory / "checkpoint.sqlite3").exists())

    def test_sqlite_checkpoint_store_serializes_real_cross_process_generation_cas(self):
        checkpoint_dir = self.root / "cross-process-checkpoint"
        checkpoint_dir.mkdir(mode=0o700)
        database = checkpoint_dir / "authority-checkpoint.sqlite3"
        SQLiteSnapshotCheckpointStore(database)
        ready_dir = checkpoint_dir / "ready"
        ready_dir.mkdir(mode=0o700)
        gate = checkpoint_dir / "go"

        worker = String.raw'''
import sys
import time
from pathlib import Path
from prototype.e09_snapshot_manifest import SnapshotCheckpoint, SQLiteSnapshotCheckpointStore

database, publication_id, ready_path, gate_path = sys.argv[1:]
store = SQLiteSnapshotCheckpointStore(database)
checkpoint = SnapshotCheckpoint(
    generation=1,
    publication_id=publication_id,
    snapshot_filename=f"e09-snapshot-g1-{publication_id}.sqlite3",
    snapshot_sha256="a" * 64,
    manifest_filename=f"e09-snapshot-g1-{publication_id}.manifest.json",
    manifest_sha256="b" * 64,
    event_high_water_marks=(("episode-a", 1),),
)
Path(ready_path).touch()
deadline = time.monotonic() + 15
while not Path(gate_path).exists():
    if time.monotonic() >= deadline:
        raise SystemExit("cross-process CAS gate timed out")
    time.sleep(0.005)
print("COMMITTED" if store.compare_and_swap(0, checkpoint) else "STALE", flush=True)
'''
        processes = []
        try:
            for publication_id in ("process-a", "process-b"):
                processes.append(subprocess.Popen(
                    [
                        sys.executable, "-c", worker,
                        str(database), publication_id,
                        str(ready_dir / f"{publication_id}.ready"), str(gate),
                    ],
                    cwd=str(Path.cwd()),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                ))

            deadline = time.monotonic() + 15
            while len(tuple(ready_dir.glob("*.ready"))) != 2:
                if time.monotonic() >= deadline:
                    self.fail("cross-process checkpoint workers did not reach the CAS barrier")
                time.sleep(0.005)
            gate.touch()

            outcomes = []
            for process in processes:
                stdout, stderr = process.communicate(timeout=15)
                self.assertEqual(process.returncode, 0, stderr)
                outcomes.append(stdout.strip())
            self.assertCountEqual(outcomes, ["COMMITTED", "STALE"])
            committed = SQLiteSnapshotCheckpointStore(
                database, read_only=True,
            ).read_committed()
            self.assertEqual(committed.generation, 1)
            self.assertIn(committed.publication_id, {"process-a", "process-b"})
        finally:
            for process in processes:
                if process.poll() is None:
                    process.kill()
                    process.wait(timeout=5)

    def test_sqlite_checkpoint_store_rejects_group_writable_or_world_accessible_paths(self):
        writable_parent = self.root / "unsafe-checkpoint-parent"
        writable_parent.mkdir(mode=0o700)
        os.chmod(writable_parent, 0o770)
        with self.assertRaisesRegex(SnapshotManifestError, "parent must not be group/world writable"):
            SQLiteSnapshotCheckpointStore(writable_parent / "checkpoint.sqlite3")

        private_parent = self.root / "private-checkpoint-parent"
        private_parent.mkdir(mode=0o700)
        database = private_parent / "checkpoint.sqlite3"
        connection = sqlite3.connect(database)
        connection.execute(
            "CREATE TABLE e09_snapshot_checkpoint ("
            "singleton INTEGER PRIMARY KEY CHECK(singleton = 1), checkpoint_json TEXT NOT NULL)"
        )
        connection.close()
        os.chmod(database, 0o660)
        with self.assertRaisesRegex(SnapshotManifestError, "mode must be 0600 or 0640"):
            SQLiteSnapshotCheckpointStore(database)

    def test_sqlite_checkpoint_store_persists_restart_and_read_only_projection(self):
        checkpoint_dir = self.root / "external-checkpoint"
        checkpoint_dir.mkdir(mode=0o700)
        database = checkpoint_dir / "authority-checkpoint.sqlite3"
        writer = SQLiteSnapshotCheckpointStore(database, database_mode=0o640)
        first = self._checkpoint(1, "persistent-1", {"episode-a": 3, "episode-b": 2})
        self.assertIsNone(writer.read_committed())
        self.assertTrue(writer.compare_and_swap(0, first))
        self.assertEqual(os.stat(database).st_mode & 0o777, 0o640)

        restarted_writer = SQLiteSnapshotCheckpointStore(database, database_mode=0o640)
        self.assertEqual(restarted_writer.read_committed(), first)
        reader = SQLiteSnapshotCheckpointStore(database, read_only=True)
        self.assertEqual(reader.read_committed(), first)
        with self.assertRaisesRegex(SnapshotManifestError, "read-only"):
            reader.compare_and_swap(1, self._checkpoint(2, "persistent-2", {
                "episode-a": 4, "episode-b": 2,
            }))

    def test_sqlite_checkpoint_store_enforces_generation_and_episode_monotonicity(self):
        checkpoint_dir = self.root / "external-checkpoint"
        checkpoint_dir.mkdir(mode=0o700)
        database = checkpoint_dir / "authority-checkpoint.sqlite3"
        store = SQLiteSnapshotCheckpointStore(database)
        first = self._checkpoint(1, "monotonic-1", {"episode-a": 3, "episode-b": 2})
        self.assertTrue(store.compare_and_swap(0, first))

        with self.assertRaisesRegex(SnapshotManifestError, "high-water mark regressed"):
            store.compare_and_swap(
                1, self._checkpoint(2, "monotonic-regressed", {
                    "episode-a": 2, "episode-b": 2,
                }),
            )
        with self.assertRaisesRegex(SnapshotManifestError, "dropped committed episode"):
            store.compare_and_swap(
                1, self._checkpoint(2, "monotonic-dropped", {"episode-a": 4}),
            )
        self.assertFalse(store.compare_and_swap(
            0, self._checkpoint(1, "stale-generation", {
                "episode-a": 4, "episode-b": 2,
            }),
        ))
        self.assertEqual(store.read_committed(), first)

        second = self._checkpoint(2, "monotonic-2", {"episode-a": 4, "episode-b": 2})
        self.assertTrue(store.compare_and_swap(1, second))
        self.assertEqual(store.read_committed(), second)

    def test_sqlite_checkpoint_store_serializes_competing_cross_instance_cas(self):
        checkpoint_dir = self.root / "external-checkpoint"
        checkpoint_dir.mkdir(mode=0o700)
        database = checkpoint_dir / "authority-checkpoint.sqlite3"
        SQLiteSnapshotCheckpointStore(database)
        barrier = threading.Barrier(2)

        def attempt(publication_id):
            independent_store = SQLiteSnapshotCheckpointStore(database)
            checkpoint = self._checkpoint(
                1, publication_id, {"episode-a": 1},
            )
            barrier.wait(timeout=5)
            return independent_store.compare_and_swap(0, checkpoint)

        with ThreadPoolExecutor(max_workers=2) as executor:
            results = list(executor.map(attempt, ("race-a", "race-b")))
        self.assertEqual(sum(results), 1)
        committed = SQLiteSnapshotCheckpointStore(database, read_only=True).read_committed()
        self.assertIn(committed.publication_id, {"race-a", "race-b"})

    def test_sqlite_checkpoint_database_must_be_outside_snapshot_publication_directory(self):
        database = self.root / "checkpoint.sqlite3"
        store = SQLiteSnapshotCheckpointStore(database)
        snapshot = self.create_snapshot(publication_id="inside-dir")
        with self.assertRaisesRegex(
            SnapshotManifestError, "outside the snapshot publication directory"
        ):
            publish_snapshot_manifest(
                snapshot_path=snapshot,
                manifest_directory=self.root,
                generation=1,
                publication_id="inside-dir",
                signer_issuer_id="authority-snapshot",
                signer_key_id="authority-ed25519-2026",
                signer_key_epoch=2,
                signer=self.signer,
                checkpoint_store=store,
                reader_gid=os.getegid(),
            )
        self.assertFalse((self.root / "e09-snapshot-g1-inside-dir.manifest.json").exists())

    def test_publishes_and_verifies_exact_committed_snapshot_pair(self):
        snapshot, manifest, checkpoint = self.publish()
        self.assertEqual(checkpoint.generation, 1)
        self.assertEqual(
            checkpoint.event_high_water_marks,
            (("episode-a", 3), ("episode-b", 2)),
        )
        verified = self.verifier.verify(
            snapshot_path=snapshot,
            manifest_path=manifest,
            checkpoint_store=self.checkpoint_store,
        )
        self.assertEqual(verified, checkpoint)
        self.assertEqual(os.stat(manifest).st_mode & 0o777, 0o440)

    def test_verifier_requires_snapshot_and_manifest_in_one_publication_directory(self):
        snapshot, manifest, _ = self.publish()
        other_directory = self.root / "other-publication"
        other_directory.mkdir()
        copied_manifest = other_directory / manifest.name
        copied_manifest.write_bytes(manifest.read_bytes())
        with self.assertRaisesRegex(SnapshotManifestError, "same publication directory"):
            self.verifier.verify(
                snapshot_path=snapshot,
                manifest_path=copied_manifest,
                checkpoint_store=self.checkpoint_store,
            )

    def test_new_generation_cannot_drop_or_rewind_committed_episode_history(self):
        self.publish(generation=1, publication_id="first", sequence_no=3)
        with self.assertRaisesRegex(
            SnapshotManifestError, "high-water mark regressed for episode 'episode-a'"
        ):
            self.publish(generation=2, publication_id="rollback", sequence_no=2)
        self.assertEqual(self.checkpoint_store.current.generation, 1)
        self.assertFalse((self.root / "e09-snapshot-g2-rollback.manifest.json").exists())

    def test_missing_external_checkpoint_fails_closed(self):
        snapshot, manifest, _ = self.publish()
        empty_store = MemoryCheckpointStore()
        with self.assertRaisesRegex(SnapshotManifestError, "no committed snapshot checkpoint"):
            self.verifier.verify(
                snapshot_path=snapshot,
                manifest_path=manifest,
                checkpoint_store=empty_store,
            )

    def test_restoring_an_older_signed_pair_is_rejected(self):
        old_snapshot, old_manifest, _ = self.publish(1, "old", 3)
        new_snapshot, new_manifest, _ = self.publish(2, "new", 4)
        self.assertEqual(self.checkpoint_store.current.generation, 2)
        with self.assertRaisesRegex(SnapshotManifestError, "not selected by the committed checkpoint"):
            self.verifier.verify(
                snapshot_path=old_snapshot,
                manifest_path=old_manifest,
                checkpoint_store=self.checkpoint_store,
            )
        self.assertEqual(
            self.verifier.verify(
                snapshot_path=new_snapshot,
                manifest_path=new_manifest,
                checkpoint_store=self.checkpoint_store,
            ).generation,
            2,
        )

    def test_tampered_snapshot_bytes_are_rejected(self):
        snapshot, manifest, _ = self.publish()
        os.chmod(snapshot, 0o640)
        with snapshot.open("ab") as handle:
            handle.write(b"tamper")
        with self.assertRaisesRegex(SnapshotManifestError, "snapshot bytes differ"):
            self.verifier.verify(
                snapshot_path=snapshot,
                manifest_path=manifest,
                checkpoint_store=self.checkpoint_store,
            )

    def test_revoked_or_untrusted_signer_epoch_is_rejected(self):
        snapshot, manifest, _ = self.publish()
        revoked = SignedSnapshotManifestVerifier(lambda *_args: False)
        with patch(
            "prototype.e09_snapshot_manifest._read_high_water_marks",
            side_effect=AssertionError("SQLite must not be opened before signature verification"),
        ) as inspect_database:
            with self.assertRaisesRegex(SnapshotManifestError, "untrusted, revoked"):
                revoked.verify(
                    snapshot_path=snapshot,
                    manifest_path=manifest,
                    checkpoint_store=self.checkpoint_store,
                )
            inspect_database.assert_not_called()

    def test_checkpoint_cas_conflict_leaves_uncommitted_pair_unaccepted(self):
        self.checkpoint_store.force_conflict = True
        snapshot = self.create_snapshot()
        with self.assertRaisesRegex(SnapshotManifestError, "lost the checkpoint compare-and-swap"):
            publish_snapshot_manifest(
                snapshot_path=snapshot,
                manifest_directory=self.root,
                generation=1,
                publication_id="pub1",
                signer_issuer_id="authority-snapshot",
                signer_key_id="authority-ed25519-2026",
                signer_key_epoch=2,
                signer=self.signer,
                checkpoint_store=self.checkpoint_store,
                reader_gid=os.getegid(),
            )
        manifest = self.root / "e09-snapshot-g1-pub1.manifest.json"
        self.assertTrue(manifest.is_file())
        self.assertIsNone(self.checkpoint_store.current)
        with self.assertRaisesRegex(SnapshotManifestError, "no committed snapshot checkpoint"):
            self.verifier.verify(
                snapshot_path=snapshot,
                manifest_path=manifest,
                checkpoint_store=self.checkpoint_store,
            )


    def test_snapshot_ed25519_keyring_binds_key_id_epoch_rotation_and_revocation(self):
        import base64
        from cryptography.hazmat.primitives import serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

        old_private = Ed25519PrivateKey.generate()
        new_private = Ed25519PrivateKey.generate()
        old_identity = ("authority-snapshot", "authority-key-2026", 1)
        new_identity = ("authority-snapshot", "authority-key-2027", 2)

        def public_bytes(private_key):
            return private_key.public_key().public_bytes(
                encoding=serialization.Encoding.Raw,
                format=serialization.PublicFormat.Raw,
            )

        class Ed25519TestSigner:
            def __init__(self, private_key):
                self.private_key = private_key

            def sign(self, issuer_id, message):
                return base64.b64encode(self.private_key.sign(message)).decode("ascii")

        old_snapshot = self.create_snapshot(
            generation=1, publication_id="key-old", sequence_no=3,
        )
        old_checkpoint = publish_snapshot_manifest(
            snapshot_path=old_snapshot,
            manifest_directory=self.root,
            generation=1,
            publication_id="key-old",
            signer_issuer_id=old_identity[0],
            signer_key_id=old_identity[1],
            signer_key_epoch=old_identity[2],
            signer=Ed25519TestSigner(old_private),
            checkpoint_store=self.checkpoint_store,
            reader_gid=os.getegid(),
        )
        old_manifest_path = self.root / old_checkpoint.manifest_filename
        old_manifest = json.loads(old_manifest_path.read_text(encoding="utf-8"))
        old_unsigned = {key: value for key, value in old_manifest.items() if key != "signature"}
        old_message = _manifest_signing_bytes(old_unsigned)
        old_signature = old_manifest["signature"]

        old_keyring = SnapshotManifestEd25519Keyring({
            old_identity: public_bytes(old_private),
        })
        with self.assertRaisesRegex(SnapshotManifestError, "revoked snapshot key identity is malformed"):
            SnapshotManifestEd25519Keyring(
                {old_identity: public_bytes(old_private)},
                revoked_keys=([old_identity[0], old_identity[1], old_identity[2]],),
            )
        self.assertTrue(old_keyring.verify(
            old_identity[0], "Ed25519", old_message, old_signature,
        ))
        wrong_epoch_keyring = SnapshotManifestEd25519Keyring({
            (old_identity[0], old_identity[1], 0): public_bytes(old_private),
        })
        self.assertFalse(wrong_epoch_keyring.verify(
            old_identity[0], "Ed25519", old_message, old_signature,
        ))
        revoked_old_keyring = SnapshotManifestEd25519Keyring(
            {
                old_identity: public_bytes(old_private),
                new_identity: public_bytes(new_private),
            },
            revoked_keys=(old_identity,),
        )
        self.assertFalse(revoked_old_keyring.verify(
            old_identity[0], "Ed25519", old_message, old_signature,
        ))

        new_snapshot = self.create_snapshot(
            generation=2, publication_id="key-new", sequence_no=4,
        )
        new_checkpoint = publish_snapshot_manifest(
            snapshot_path=new_snapshot,
            manifest_directory=self.root,
            generation=2,
            publication_id="key-new",
            signer_issuer_id=new_identity[0],
            signer_key_id=new_identity[1],
            signer_key_epoch=new_identity[2],
            signer=Ed25519TestSigner(new_private),
            checkpoint_store=self.checkpoint_store,
            reader_gid=os.getegid(),
        )
        new_manifest_path = self.root / new_checkpoint.manifest_filename
        rollover_keyring = SnapshotManifestEd25519Keyring({
            old_identity: public_bytes(old_private),
            new_identity: public_bytes(new_private),
        })
        new_manifest = json.loads(new_manifest_path.read_text(encoding="utf-8"))
        new_unsigned = {key: value for key, value in new_manifest.items() if key != "signature"}
        new_message = _manifest_signing_bytes(new_unsigned)
        self.assertTrue(rollover_keyring.verify(
            new_identity[0], "Ed25519", new_message, new_manifest["signature"],
        ))
        self.assertFalse(old_keyring.verify(
            new_identity[0], "Ed25519", new_message, new_manifest["signature"],
        ))
        self.assertTrue(
            SignedSnapshotManifestVerifier(rollover_keyring).verify(
                snapshot_path=new_snapshot,
                manifest_path=new_manifest_path,
                checkpoint_store=self.checkpoint_store,
            ) == new_checkpoint
        )
        self.assertNotEqual(old_keyring.verifier_id, rollover_keyring.verifier_id)
        self.assertNotEqual(old_keyring.verifier_id, revoked_old_keyring.verifier_id)

    def test_end_to_end_authority_publisher_commits_immutable_generations(self):
        os.chown(self.root, -1, os.getegid())
        os.chmod(self.root, 0o750)
        source = self.root / "authority.sqlite3"
        snapshot_dir = self.root / "snapshot-publication"
        snapshot_dir.mkdir(mode=0o750)
        checkpoint_dir = self.root / "external-checkpoint"
        checkpoint_dir.mkdir(mode=0o700)
        checkpoint_path = checkpoint_dir / "anchor.sqlite3"
        checkpoint_store = SQLiteSnapshotCheckpointStore(
            checkpoint_path, database_mode=0o640,
        )
        read_only_checkpoint_store = SQLiteSnapshotCheckpointStore(
            checkpoint_path, read_only=True,
        )
        store = SQLiteEvidenceStore(source)
        try:
            store.append_event(
                episode_id="episode-live",
                event_id="observation-1",
                event_type="observation",
                idempotency_key="observation-1",
                payload={"observation_id": "observation-1", "scope": "world/test"},
            )
            first = publish_signed_authority_snapshot(
                source_database_path=source,
                publication_directory=snapshot_dir,
                signer_issuer_id="authority-snapshot",
                signer_key_id="authority-ed25519-2026",
                signer_key_epoch=2,
                signer=self.signer,
                checkpoint_store=checkpoint_store,
                reader_gid=os.getegid(),
                publication_id="live-one",
            )
            self.assertEqual(first.event_count, 1)
            self.assertEqual(read_only_checkpoint_store.read_committed(), first.checkpoint)
            old_snapshot_bytes = Path(first.snapshot_path).read_bytes()

            store.append_event(
                episode_id="episode-live",
                event_id="observation-2",
                event_type="observation",
                idempotency_key="observation-2",
                payload={"observation_id": "observation-2", "scope": "world/test"},
            )
            # Re-open the publisher adapter to simulate a process restart between generations.
            restarted_checkpoint_store = SQLiteSnapshotCheckpointStore(
                checkpoint_path, database_mode=0o640,
            )
            second = publish_signed_authority_snapshot(
                source_database_path=source,
                publication_directory=snapshot_dir,
                signer_issuer_id="authority-snapshot",
                signer_key_id="authority-ed25519-2026",
                signer_key_epoch=2,
                signer=self.signer,
                checkpoint_store=restarted_checkpoint_store,
                reader_gid=os.getegid(),
                publication_id="live-two",
            )
            self.assertEqual(second.checkpoint.generation, 2)
            self.assertEqual(second.event_count, 2)
            self.assertEqual(Path(first.snapshot_path).read_bytes(), old_snapshot_bytes)
            self.assertEqual(read_only_checkpoint_store.read_committed(), second.checkpoint)
            self.verifier.verify(
                snapshot_path=second.snapshot_path,
                manifest_path=second.manifest_path,
                checkpoint_store=read_only_checkpoint_store,
            )
            with self.assertRaisesRegex(SnapshotManifestError, "not selected by the committed checkpoint"):
                self.verifier.verify(
                    snapshot_path=first.snapshot_path,
                    manifest_path=first.manifest_path,
                    checkpoint_store=read_only_checkpoint_store,
                )
        finally:
            store.close()

    def test_rejects_generation_reuse_and_manifest_overwrite(self):
        snapshot, _, _ = self.publish()
        with self.assertRaisesRegex(SnapshotManifestError, "generation by exactly one"):
            publish_snapshot_manifest(
                snapshot_path=snapshot,
                manifest_directory=self.root,
                generation=1,
                publication_id="pub1",
                signer_issuer_id="authority-snapshot",
                signer_key_id="authority-ed25519-2026",
                signer_key_epoch=2,
                signer=self.signer,
                checkpoint_store=self.checkpoint_store,
                reader_gid=os.getegid(),
            )


if __name__ == "__main__":
    unittest.main()
