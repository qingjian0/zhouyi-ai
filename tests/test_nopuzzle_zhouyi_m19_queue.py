from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from prototype.nopuzzle_zhouyi_m19_queue import build_nopuzzle_zhouyi_m19_queue
from prototype.nopuzzle_zhouyi_witness import build_nopuzzle_witness_manifest
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "external" / "cc-by-sa-4.0" / "nopuzzle-zhiyi"


class NoPuzzleZhouyiM19QueueTests(unittest.TestCase):
    def _build(self, root: Path):
        m1_db = root / "m1.sqlite3"
        candidate_dir = root / "candidate"
        queue_dir = root / "m19"
        manifest = build_nopuzzle_witness_manifest(
            SOURCE_DIR, candidate_dir, ingestor=SQLiteEvidenceIngestor(m1_db)
        )
        report = build_nopuzzle_zhouyi_m19_queue(
            candidate_manifest_path=candidate_dir / "manifest.json",
            m1_database_path=m1_db, output_dir=queue_dir,
        )
        return manifest, report, queue_dir

    def test_builds_all_layer_separated_m19_pending_packets_from_exact_m1_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest, report, output = self._build(Path(directory))
            self.assertEqual(manifest["record_count"], 296)
            self.assertEqual(report["record_count"], 296)
            self.assertEqual(report["layer_count"], 12)
            self.assertEqual(report["source_revision_count"], 133)
            self.assertEqual(report["m1_verified_record_count"], 296)
            self.assertEqual(report["m19_pending_packet_count"], 296)
            self.assertEqual(report["m19_status_counts"], {"source_unverified": 296})
            self.assertEqual(report["ai_reviews_completed"], 0)
            self.assertEqual(report["ai_adjudicated_records"], 0)
            self.assertEqual(report["source_family_count"], 1)
            self.assertFalse(report["source_verification_complete"])
            self.assertFalse(report["training_rights_cleared"])
            self.assertEqual(report["gold_admitted"], 0)
            self.assertEqual(report["training_eligible"], 0)
            self.assertEqual(report["layer_record_counts"]["zhouyi_jing_base"], 64)
            self.assertEqual(report["layer_record_counts"]["zhouyi_xici_shang"], 12)

            rows = [
                json.loads(line)
                for line in (output / "cc_by_sa_4.0.jsonl").read_text(encoding="utf-8").splitlines()
                if line
            ]
            self.assertEqual(len(rows), 296)
            row = rows[0]
            self.assertEqual(row["m19_packet"]["source"]["source_status"], "unverified_transcription")
            self.assertEqual(row["m19_packet"]["annotations"], [])
            self.assertIsNone(row["m19_packet"]["adjudication"])
            self.assertEqual(row["m19_assessment"]["status"], "source_unverified")
            self.assertFalse(row["m19_assessment"]["gold_eligible"])
            self.assertIn("fewer_than_two_independent_ai_reviewers", row["m19_assessment"]["blockers"])
            self.assertEqual(row["source_family"], "nopuzzle_zhiyi_wikisource")
            self.assertEqual(row["license_id"], "CC BY-SA 4.0")
            self.assertTrue(row["m1_evidence_refs"])
            self.assertTrue(row["m1_segments"])
            self.assertFalse(row["gold_admitted"])
            self.assertFalse(row["training_eligible"])

            saved = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["record_count"], 296)
            self.assertEqual(saved["files"]["cc_by_sa_4.0.jsonl"]["record_count"], 296)

    def test_rejects_manifest_digest_mismatch_against_m1(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            candidate_dir = root / "candidate"
            m1_db = root / "m1.sqlite3"
            build_nopuzzle_witness_manifest(
                SOURCE_DIR, candidate_dir, ingestor=SQLiteEvidenceIngestor(m1_db)
            )
            manifest_path = candidate_dir / "manifest.json"
            candidate = json.loads(manifest_path.read_text(encoding="utf-8"))
            candidate["layers"][0]["records"][0]["m1_span_sha256"] = "0" * 64
            manifest_path.write_text(json.dumps(candidate), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                build_nopuzzle_zhouyi_m19_queue(
                    candidate_manifest_path=manifest_path,
                    m1_database_path=m1_db, output_dir=root / "m19",
                )


if __name__ == "__main__":
    unittest.main()
