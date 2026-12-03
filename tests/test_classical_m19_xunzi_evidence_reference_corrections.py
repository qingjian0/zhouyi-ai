"""Contract tests for append-only Xunzi M19 evidence locator corrections."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import unittest


ARTIFACT = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "classical_m19_xunzi_evidence_reference_corrections_2026-12-04.json"
)


def _canonical_reference_id(reference: dict) -> str:
    payload = {
        key: value
        for key, value in reference.items()
        if key != "reference_id"
    }
    canonical = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return "m1:" + hashlib.sha256(canonical).hexdigest()


class XunziM19EvidenceReferenceCorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.artifact = json.loads(ARTIFACT.read_text(encoding="utf-8"))

    def test_correction_set_is_append_only_and_does_not_admit_gold(self):
        artifact = self.artifact
        self.assertEqual(artifact["schema_version"], 1)
        self.assertTrue(artifact["policy"]["original_m19_packet_immutable"])
        self.assertTrue(artifact["policy"]["original_review_input_digests_unchanged"])
        self.assertTrue(artifact["policy"]["correction_does_not_change_m19_decision"])
        self.assertTrue(artifact["policy"]["correction_does_not_admit_gold"])
        self.assertEqual(artifact["verification"]["gold_admitted"], 0)
        self.assertEqual(artifact["verification"]["training_eligible"], 0)
        self.assertFalse(artifact["verification"]["physical_witness_verified"])
        self.assertFalse(artifact["verification"]["m19_source_status_updated"])

    def test_each_corrected_reference_is_canonical_and_contains_exact_quote(self):
        corrections = self.artifact["corrections"]
        self.assertEqual(
            {item["case_id"] for item in corrections},
            {
                "classical16:xunzi:KR3a0002_005",
                "classical16:xunzi:KR3a0002_007",
            },
        )
        for item in corrections:
            original = item["original_evidence_ref"]
            corrected = item["corrected_evidence_ref"]
            quote = item["exact_quote_span"]
            self.assertEqual(item["decision"], "accept")
            self.assertEqual(original["document_id"], corrected["document_id"])
            self.assertEqual(original["source_version"], corrected["source_version"])
            self.assertNotEqual(original["reference_id"], corrected["reference_id"])
            self.assertEqual(_canonical_reference_id(corrected), corrected["reference_id"])
            self.assertEqual(
                quote["absolute_byte_start"],
                corrected["byte_start"] + quote["chunk_byte_start"],
            )
            self.assertEqual(
                quote["absolute_byte_end"],
                corrected["byte_start"] + quote["chunk_byte_end"],
            )
            self.assertGreater(quote["absolute_byte_end"], quote["absolute_byte_start"])
            self.assertEqual(
                len(quote["text"].encode("utf-8")),
                quote["absolute_byte_end"] - quote["absolute_byte_start"],
            )
            self.assertEqual(
                hashlib.sha256(quote["text"].encode("utf-8")).hexdigest(),
                quote["span_sha256"],
            )
            self.assertLessEqual(corrected["byte_start"], quote["absolute_byte_start"])
            self.assertGreaterEqual(corrected["byte_end"], quote["absolute_byte_end"])


if __name__ == "__main__":
    unittest.main()
