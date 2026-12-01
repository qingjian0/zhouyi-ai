import io
import json
from pathlib import Path
import tempfile
import unittest

from prototype.classical_gold_review_queue import build_classical_16_review_queue
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor


class ClassicalGoldReviewQueueTests(unittest.TestCase):
    def _fixture(self, root: Path, *, corrupt_digest: bool = False, bad_license: bool = False):
        database = root / "m1.sqlite3"
        ingestor = SQLiteEvidenceIngestor(database)
        definitions = (
            (
                "zhouyi_jing", "周易经", "doc-zhouyi", "乾元亨利贞",
                "CC0-1.0", "gujilab", "zhouyi#1", "乾（卦一）",
            ),
            (
                "xunzi", "荀子", "doc-xunzi", "荀子文本材料",
                "CC BY-SA 4.0" if not bad_license else "CC BY-NC-SA 4.0",
                "ect_krp", "KR3a0012_001", "劝学篇",
            ),
        )
        works = []
        for work_id, title, document_id, text, license_id, family, record_id, locator in definitions:
            raw = text.encode("utf-8")
            ingestor.ingest(
                document_id,
                f"https://example.org/{work_id}.jsonl",
                io.BytesIO(raw),
                chunk_bytes=9,
            )
            digest = "0" * 64 if corrupt_digest and work_id == "zhouyi_jing" else __import__("hashlib").sha256(raw).hexdigest()
            works.append({
                "work_id": work_id,
                "title": title,
                "source_family": family,
                "upstream_commit": "a" * 40,
                "upstream_url": f"https://example.org/{work_id}",
                "upstream_raw_path": f"{work_id}.jsonl",
                "upstream_license_declaration": license_id,
                "layer_status": "candidate_requires_review",
                **({
                    "source_quality_audit": {
                        "status": "requires_record_repair_and_witness_review",
                        "merged_records": [{
                            "record_id": "zhouyi#1",
                            "metadata_chapter": "乾",
                            "embedded_hexagrams": ["乾", "屯"],
                        }],
                        "duplicate_hexagrams": {"屯": ["zhouyi#1", "zhouyi#68"]},
                        "missing_edition_witness_fields": ["edition", "witness_id"],
                        "ten_wing_titles_not_separate": ["文言"],
                    }
                } if work_id == "zhouyi_jing" else {}),
                "records": [{
                    "upstream_record_id": record_id,
                    "chapter": locator,
                    "m1_document_id": document_id,
                    "m1_byte_start": 0,
                    "m1_byte_end": len(raw),
                    "text_sha256": digest,
                    "m1_span_sha256": digest,
                    "utf8_bytes": len(raw),
                    "upstream_metadata": {"category": "经"},
                }],
            })
        manifest = root / "candidate_manifest.json"
        manifest.write_text(
            json.dumps({"schema_version": "1.0", "works": works}, ensure_ascii=False),
            encoding="utf-8",
        )
        return manifest, database

    def test_builds_license_separated_m19_pending_packets_with_exact_m1_spans(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, database = self._fixture(root)
            output = root / "queue"
            report = build_classical_16_review_queue(
                candidate_manifest_path=manifest,
                m1_database_path=database,
                output_dir=output,
                work_ids=("zhouyi_jing", "xunzi"),
            )
            self.assertEqual(report["work_count"], 2)
            self.assertEqual(report["record_count"], 2)
            self.assertEqual(report["m1_verified_record_count"], 2)
            self.assertEqual(report["gold_admitted"], 0)
            self.assertEqual(report["training_eligible"], 0)
            self.assertEqual(report["ai_reviews_completed"], 0)
            self.assertEqual(report["ai_adjudicated_records"], 0)
            self.assertEqual(report["m19_status_counts"], {"source_unverified": 2})
            self.assertEqual(report["license_cohorts"]["CC0-1.0"]["record_count"], 1)
            self.assertEqual(report["license_cohorts"]["CC BY-SA 4.0"]["record_count"], 1)

            cc0 = (output / "cc0.jsonl").read_text(encoding="utf-8").splitlines()
            share_alike = (output / "cc_by_sa_4.0.jsonl").read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(cc0), 1)
            self.assertEqual(len(share_alike), 1)
            row = json.loads(cc0[0])
            self.assertEqual(row["text"], "乾元亨利贞")
            self.assertEqual(row["m19_packet"]["source"]["source_status"], "unverified_transcription")
            self.assertIn("record_contains_multiple_hexagram_sections", row["source_review_warnings"])
            self.assertIn("duplicate_hexagram_occurrence:屯", row["source_review_warnings"])
            self.assertIn("edition_witness_page_locators_missing", row["source_review_warnings"])
            self.assertIn("base_corpus_has_embedded_ten_wing_layers", row["source_review_warnings"])
            self.assertIn("Source-quality warnings:", row["m19_packet"]["source"]["verification_note"])
            self.assertEqual(row["source_quality_audit"]["status"], "requires_record_repair_and_witness_review")
            self.assertEqual(row["m19_packet"]["annotations"], [])
            self.assertIsNone(row["m19_packet"]["adjudication"])
            self.assertFalse(row["m19_assessment"]["gold_eligible"])
            self.assertIn("fewer_than_two_independent_ai_reviewers", row["m19_assessment"]["blockers"])
            self.assertEqual(len(row["m1_evidence_refs"]), 2)
            self.assertEqual(row["m1_record_span"]["byte_end"], len("乾元亨利贞".encode("utf-8")))

    def test_rejects_candidate_digest_that_does_not_match_m1_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, database = self._fixture(root, corrupt_digest=True)
            with self.assertRaisesRegex(ValueError, "digest mismatch"):
                build_classical_16_review_queue(
                    candidate_manifest_path=manifest,
                    m1_database_path=database,
                    output_dir=root / "queue",
                    work_ids=("zhouyi_jing",),
                )

    def test_rejects_non_allowlisted_license_cohort(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, database = self._fixture(root, bad_license=True)
            with self.assertRaisesRegex(ValueError, "unsupported or missing source license"):
                build_classical_16_review_queue(
                    candidate_manifest_path=manifest,
                    m1_database_path=database,
                    output_dir=root / "queue",
                    work_ids=("xunzi",),
                )

    def test_rejects_missing_target_work_in_candidate_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest, database = self._fixture(root)
            with self.assertRaisesRegex(ValueError, "missing agreed works"):
                build_classical_16_review_queue(
                    candidate_manifest_path=manifest,
                    m1_database_path=database,
                    output_dir=root / "queue",
                    work_ids=("zhouyi_jing", "shangshu"),
                )


if __name__ == "__main__":
    unittest.main()
