import tempfile
import unittest
import zipfile
from pathlib import Path
from prototype.classiang_native_seed_artifact_extract import ALLOWLIST, extract_allowlisted_members

class SeedArtifactAllowlistTests(unittest.TestCase):
    def make_archive(self, root):
        archive = root / "seed.zip"
        with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
            for name in ALLOWLIST:
                z.writestr(name, ("payload:" + name).encode())
            z.writestr("source_text_seed/locked_test.jsonl", b"SECRET-LOCKED-TEST")
            z.writestr("source_text_seed/cc_by_sa_4.0/locked_test.jsonl", b"SECRET-LOCKED-TEST")
            z.writestr("unexpected/extra.txt", b"must-not-extract")
        return archive
    def test_extracts_only_allowlisted_train_dev_and_m1_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); archive = self.make_archive(root); destination = root / "out"
            report = extract_allowlisted_members(archive, destination)
            actual = {p.relative_to(destination).as_posix() for p in destination.rglob("*") if p.is_file()}
            self.assertEqual(actual, set(ALLOWLIST))
            self.assertFalse((destination / "source_text_seed/locked_test.jsonl").exists())
            self.assertFalse((destination / "source_text_seed/cc_by_sa_4.0/locked_test.jsonl").exists())
            self.assertFalse(report["locked_test_members_extracted"])
    def test_requires_every_allowlisted_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); archive = root / "missing.zip"
            with zipfile.ZipFile(archive, "w") as z:
                for name in ALLOWLIST[:-1]: z.writestr(name, b"x")
            with self.assertRaisesRegex(ValueError, "missing required allowlisted"):
                extract_allowlisted_members(archive, root / "out")
    def test_rejects_duplicate_required_member(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); archive = self.make_archive(root)
            with zipfile.ZipFile(archive, "a") as z: z.writestr(ALLOWLIST[0], b"duplicate")
            with self.assertRaisesRegex(ValueError, "duplicate ZIP member"):
                extract_allowlisted_members(archive, root / "out")
if __name__ == "__main__":
    unittest.main()
