import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.m67_interactive_intake import (
    M67IntakeError, build_preliminary_record, validate_record, verify_scan_file,
)


class InteractiveIntakeTests(unittest.TestCase):
    def setUp(self):
        self.image = b"pinned image"
        self.task = {
            "task_id": "m67-p09-received-text",
            "digital_page_number": 9,
            "layer_id": "received_wenyan_base_text_candidate",
            "layer_type": "received_base_text",
            "page_image_sha256": hashlib.sha256(self.image).hexdigest(),
            "page_image_size_bytes": len(self.image),
            "page_image_local_file": "page-9.jpg",
        }
        self.tasks = {self.task["task_id"]: self.task}

    def record(self, text="乾元用九", unresolved=None):
        return build_preliminary_record(
            task=self.task, transcription=text, unresolved=unresolved or [],
            session_disclosure="Single interactive ChatGPT GPT-6 session; no independent reviewer claim.",
        )

    @staticmethod
    def resign(row):
        unsigned = dict(row)
        unsigned.pop("record_sha256", None)
        canonical = json.dumps(unsigned, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        row["record_sha256"] = hashlib.sha256(canonical).hexdigest()

    def test_builds_non_gold_record_bound_to_pinned_task(self):
        row = self.record()
        validate_record(row, self.tasks)
        self.assertEqual(row["transcription_status"], "single_model_preliminary")
        self.assertFalse(row["gold_admitted"])
        self.assertFalse(row["training_eligible"])
        self.assertIsNone(row["model"]["provider_invocation_id"])

    def test_unresolved_glyph_requires_placeholder(self):
        with self.assertRaises(M67IntakeError):
            self.record("乾元用九", [{"location": "col 2 glyph 3", "candidates": [], "reason": "blurred"}])

    def test_placeholder_requires_one_unresolved_record_per_glyph(self):
        with self.assertRaises(M67IntakeError):
            self.record("乾元□□", [{"location": "col 2 glyph 3", "candidates": [], "reason": "blurred"}])

    def test_unresolved_structure_is_revalidated_after_record_creation(self):
        row = self.record("乾元□九", [{"location": "col 2 glyph 3", "candidates": ["用"], "reason": "blurred"}])
        row["unresolved"][0]["candidates"] = "用"
        self.resign(row)
        with self.assertRaises(M67IntakeError):
            validate_record(row, self.tasks)

    def test_rejects_changed_scan_digest_in_record(self):
        row = self.record()
        row["task"]["page_image_sha256"] = "0" * 64
        with self.assertRaises(M67IntakeError):
            validate_record(row, self.tasks)

    def test_rejects_gold_upgrade(self):
        row = self.record()
        row["gold_admitted"] = True
        self.resign(row)
        with self.assertRaises(M67IntakeError):
            validate_record(row, self.tasks)

    def test_rejects_source_or_rights_status_upgrade(self):
        for field, value in (
            ("source_status", "verified"),
            ("transcription_rights_status", "approved"),
            ("m1_ingested", True),
            ("training_eligible", True),
        ):
            row = self.record()
            row[field] = value
            self.resign(row)
            with self.subTest(field=field), self.assertRaises(M67IntakeError):
                validate_record(row, self.tasks)

    def test_rejects_digest_tampering(self):
        row = self.record()
        row["transcription_utf8"] += "改"
        with self.assertRaises(M67IntakeError):
            validate_record(row, self.tasks)

    def test_verifies_actual_scan_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "page-9.jpg"
            image_path.write_bytes(self.image)
            verify_scan_file(self.task, Path(directory))
            image_path.write_bytes(b"changed image")
            with self.assertRaises(M67IntakeError):
                verify_scan_file(self.task, Path(directory))

    def test_rejects_unsafe_scan_filename(self):
        task = dict(self.task, page_image_local_file="../page-9.jpg")
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(M67IntakeError):
                verify_scan_file(task, Path(directory))

    def test_rejects_scan_symlink_escape(self):
        with tempfile.TemporaryDirectory() as directory, tempfile.TemporaryDirectory() as outside:
            outside_image = Path(outside) / "page-9.jpg"
            outside_image.write_bytes(self.image)
            link = Path(directory) / "page-9.jpg"
            link.symlink_to(outside_image)
            with self.assertRaises(M67IntakeError):
                verify_scan_file(self.task, Path(directory))


if __name__ == "__main__":
    unittest.main()
