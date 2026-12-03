import hashlib
import unittest

from prototype.m67_interactive_intake import (
    M67IntakeError, build_preliminary_record, validate_record,
)


class InteractiveIntakeTests(unittest.TestCase):
    def setUp(self):
        image = b"pinned image"
        self.task = {
            "task_id": "m67-p09-received-text",
            "digital_page_number": 9,
            "layer_id": "received_wenyan_base_text_candidate",
            "layer_type": "received_base_text",
            "page_image_sha256": hashlib.sha256(image).hexdigest(),
            "page_image_size_bytes": len(image),
            "page_image_local_file": "page-9.jpg",
        }
        self.tasks = {self.task["task_id"]: self.task}

    def record(self, text="乾元用九"):
        return build_preliminary_record(
            task=self.task, transcription=text, unresolved=[],
            session_disclosure="Single interactive ChatGPT GPT-6 session; no independent reviewer claim.",
        )

    def test_builds_non_gold_record_bound_to_pinned_task(self):
        row = self.record()
        validate_record(row, self.tasks)
        self.assertEqual(row["transcription_status"], "single_model_preliminary")
        self.assertFalse(row["gold_admitted"])
        self.assertFalse(row["training_eligible"])
        self.assertIsNone(row["model"]["provider_invocation_id"])

    def test_unresolved_glyph_requires_placeholder(self):
        with self.assertRaises(M67IntakeError):
            build_preliminary_record(
                task=self.task, transcription="乾元用九",
                unresolved=[{"location":"col 2 glyph 3","candidates":[],"reason":"blurred"}],
                session_disclosure="one session",
            )

    def test_placeholder_requires_unresolved_record(self):
        with self.assertRaises(M67IntakeError):
            self.record("乾元□九")

    def test_rejects_changed_scan_digest(self):
        row = self.record()
        row["task"]["page_image_sha256"] = "0" * 64
        with self.assertRaises(M67IntakeError):
            validate_record(row, self.tasks)

    def test_rejects_gold_upgrade(self):
        row = self.record()
        row["gold_admitted"] = True
        with self.assertRaises(M67IntakeError):
            validate_record(row, self.tasks)

    def test_rejects_digest_tampering(self):
        row = self.record()
        row["transcription_utf8"] += "改"
        with self.assertRaises(M67IntakeError):
            validate_record(row, self.tasks)


if __name__ == "__main__":
    unittest.main()
