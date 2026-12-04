from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.nopuzzle_zhouyi_witness import (
    build_nopuzzle_witness_manifest,
)
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "external" / "cc-by-sa-4.0" / "nopuzzle-zhiyi"
EXPECTED_LAYER_COUNTS = {
    "zhouyi_jing_base": 64,
    "zhouyi_daxiang": 64,
    "zhouyi_special_use": 2,
    "zhouyi_tuan": 64,
    "zhouyi_xiaoxiang": 64,
    "zhouyi_special_use_xiang": 2,
    "zhouyi_wenyan": 2,
    "zhouyi_xici_shang": 12,
    "zhouyi_xici_xia": 9,
    "zhouyi_shuogua": 11,
    "zhouyi_xugua": 1,
    "zhouyi_zagua": 1,
}


class NoPuzzleZhouyiM1WitnessTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.output_dir = self.root / "candidate-output"
        self.database = self.root / "m1.sqlite3"
        self.ingestor = SQLiteEvidenceIngestor(self.database)

    def test_all_text_layers_ingest_with_exact_m1_spans(self) -> None:
        manifest = build_nopuzzle_witness_manifest(
            SOURCE_DIR, self.output_dir, ingestor=self.ingestor
        )
        self.assertEqual(manifest["status"], "m1_candidate_evidence_only")
        self.assertEqual(manifest["layer_count"], 12)
        self.assertEqual(manifest["record_count"], 296)
        self.assertEqual(manifest["m1_document_count"], 12)
        self.assertEqual(manifest["m1_manifest_verified_count"], 12)
        self.assertFalse(manifest["gold_admitted"])
        self.assertFalse(manifest["training_eligible"])
        self.assertTrue(manifest["text_only"])
        self.assertFalse(manifest["ocr_used"])
        self.assertFalse(manifest["normalization_performed"])

        layers = {layer["layer_id"]: layer for layer in manifest["layers"]}
        self.assertEqual(set(layers), set(EXPECTED_LAYER_COUNTS))
        resolver = SQLiteEvidenceRefResolver(self.database)

        with sqlite3.connect(self.database) as db:
            document_count = db.execute(
                "SELECT COUNT(*) FROM ingest_documents"
            ).fetchone()[0]
            self.assertEqual(document_count, 12)

            for layer_id, expected_count in EXPECTED_LAYER_COUNTS.items():
                layer = layers[layer_id]
                self.assertEqual(layer["source_page_record_count"], expected_count)
                self.assertEqual(layer["m1_document_id"] is not None, True)
                self.assertTrue(layer["m1_manifest_verified"])
                self.assertEqual(layer["gold_admitted"], False)
                self.assertEqual(layer["training_eligible"], False)
                resolver.verify_document_manifest(layer["m1_document_id"])

                rows = db.execute(
                    """SELECT byte_start, byte_end, text_utf8
                       FROM evidence_chunks
                       WHERE document_id=? ORDER BY ordinal""",
                    (layer["m1_document_id"],),
                ).fetchall()
                document_bytes = b"".join(bytes(row[2]) for row in rows)

                for record in layer["records"]:
                    record_bytes = Path(record["text_path"]).read_bytes()
                    self.assertEqual(len(record_bytes), record["utf8_bytes"])
                    self.assertEqual(
                        __import__("hashlib").sha256(record_bytes).hexdigest(),
                        record["text_sha256"],
                    )
                    start, end = record["m1_byte_start"], record["m1_byte_end"]
                    self.assertEqual(document_bytes[start:end], record_bytes)
                    self.assertEqual(
                        __import__("hashlib").sha256(document_bytes[start:end]).hexdigest(),
                        record["m1_span_sha256"],
                    )
                    self.assertIn(
                        f"oldid={record['source_revision_id']}",
                        record["source_revision_url"],
                    )
                    self.assertFalse(record["gold_admitted"])
                    self.assertFalse(record["training_eligible"])

                    for segment in record["segments"]:
                        segment_bytes = segment["text"].encode("utf-8")
                        seg_start = segment["m1_byte_start"]
                        seg_end = segment["m1_byte_end"]
                        self.assertEqual(document_bytes[seg_start:seg_end], segment_bytes)
                        self.assertEqual(
                            __import__("hashlib").sha256(segment_bytes).hexdigest(),
                            segment["span_sha256"],
                        )

    def test_textual_layers_remain_separate(self) -> None:
        manifest = build_nopuzzle_witness_manifest(
            SOURCE_DIR, self.output_dir, ingestor=self.ingestor
        )
        layers = {layer["layer_id"]: layer for layer in manifest["layers"]}

        def fields(layer_id: str) -> set[str]:
            return {
                segment["field"]
                for record in layers[layer_id]["records"]
                for segment in record["segments"]
            }

        self.assertEqual(fields("zhouyi_jing_base"), {"judgmentOriginal", "lineTexts"})
        self.assertEqual(fields("zhouyi_daxiang"), {"imageText"})
        self.assertEqual(fields("zhouyi_special_use"), {"specialUseText"})
        self.assertEqual(fields("zhouyi_tuan"), {"tuanParagraphs"})
        self.assertEqual(fields("zhouyi_xiaoxiang"), {"smallImageTexts"})
        self.assertEqual(fields("zhouyi_special_use_xiang"), {"specialUseImageText"})
        self.assertEqual(fields("zhouyi_wenyan"), {"wenyanParagraphs"})
        for layer_id in (
            "zhouyi_xici_shang", "zhouyi_xici_xia", "zhouyi_shuogua",
            "zhouyi_xugua", "zhouyi_zagua",
        ):
            self.assertEqual(fields(layer_id), {"paragraphs"})

    def test_repeated_ingestion_is_idempotent_and_manifest_is_reproducible(self) -> None:
        first = build_nopuzzle_witness_manifest(
            SOURCE_DIR, self.output_dir, ingestor=self.ingestor
        )
        with sqlite3.connect(self.database) as db:
            before = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(length(text_utf8)), 0) FROM evidence_chunks"
            ).fetchone()
        second = build_nopuzzle_witness_manifest(
            SOURCE_DIR, self.output_dir, ingestor=self.ingestor
        )
        with sqlite3.connect(self.database) as db:
            after = db.execute(
                "SELECT COUNT(*), COALESCE(SUM(length(text_utf8)), 0) FROM evidence_chunks"
            ).fetchone()
        self.assertEqual(before, after)
        self.assertEqual(
            [item["m1_document_id"] for item in first["layers"]],
            [item["m1_document_id"] for item in second["layers"]],
        )
        saved = json.loads((self.output_dir / "manifest.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["record_count"], 296)
        self.assertFalse(saved["gold_admitted"])
        self.assertFalse(saved["training_eligible"])


if __name__ == "__main__":
    unittest.main()
