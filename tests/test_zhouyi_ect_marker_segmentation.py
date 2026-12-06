from __future__ import annotations

import json
import unittest
from collections import Counter
from pathlib import Path

from prototype.zhouyi_ect_record_segmenter import (
    build_zhouyi_ect_structure,
    git_blob_sha1,
    split_explicit_marker_segments,
)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class ZhouyiEctMarkerSegmentationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = [
            json.loads(line)
            for line in (DATA / "zhouyi_ect_source_record_structure_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.segments = [
            json.loads(line)
            for line in (DATA / "zhouyi_ect_explicit_marker_segments_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.report = json.loads(
            (DATA / "zhouyi_ect_marker_segmentation_report_v1.json").read_text(encoding="utf-8")
        )

    def test_64_hexagram_records_and_five_ten_wings_records(self):
        self.assertEqual(len(self.records), 69)
        hexagrams = [item for item in self.records if item["record_type"] == "hexagram_entry_candidate"]
        wings = [item for item in self.records if item["record_type"] == "ten_wings_chapter_candidate"]
        self.assertEqual(len(hexagrams), 64)
        self.assertEqual(len(wings), 5)
        self.assertEqual(
            [item["hexagram_symbol_candidate"] for item in hexagrams],
            [chr(0x4DC0 + index) for index in range(64)],
        )
        self.assertEqual(len({item["hexagram_symbol_candidate"] for item in hexagrams}), 64)
        self.assertEqual(
            [item["ten_wings_key_candidate"] for item in wings],
            ["xi_ci_shang", "xi_ci_xia", "shuo_gua", "xu_gua", "za_gua"],
        )

    def test_three_source_prefix_anomalies_are_preserved_not_corrected(self):
        anomalies = [item for item in self.records if item.get("leading_symbol_anomaly")]
        self.assertEqual(
            [item["source_record_id"] for item in anomalies],
            ["KR1a0001_018", "KR1a0001_029", "KR1a0001_039"],
        )
        for item in anomalies:
            self.assertEqual(item["leading_symbol_anomaly"]["expected_symbol_codepoint_position"], 2)
            self.assertEqual(item["structure_status"], "sequence_verified_with_source_prefix_anomaly")

    def test_explicit_marker_counts_and_segment_totals(self):
        self.assertEqual(len(self.segments), 578)
        self.assertEqual(self.report["summary"]["explicit_marker_segments"], 578)
        self.assertEqual(
            self.report["summary"]["decoded_field_marker_counts"],
            {"彖曰": 64, "象曰": 443, "文言曰": 2},
        )
        candidate_layers = Counter(item["candidate_layer"] for item in self.segments)
        self.assertEqual(candidate_layers["pre_commentary_marker_text_candidate"], 64)
        self.assertEqual(candidate_layers["tuan_marker_delimited_commentary_candidate"], 64)
        self.assertEqual(candidate_layers["xiang_marker_delimited_commentary_candidate"], 443)
        self.assertEqual(candidate_layers["wenyan_marker_delimited_commentary_candidate"], 2)
        self.assertEqual(candidate_layers["ten_wings_chapter_text_candidate"], 5)

    def test_half_open_decoded_field_ranges_cover_each_record_exactly(self):
        records = {item["source_record_id"]: item for item in self.records}
        groups = {}
        for segment in self.segments:
            groups.setdefault(segment["source_record_id"], []).append(segment)
            self.assertEqual(segment["offset_space"], "decoded_field_utf8")
            self.assertEqual(segment["range_convention"], "half_open")
            self.assertIsNone(segment["source_file_byte_offsets"])
            self.assertEqual(segment["attribution"], "unassigned")
            self.assertNotIn("text", segment)
            self.assertEqual(segment["admission"]["gold_status"], "not_reviewed")
            self.assertFalse(segment["admission"]["training_eligible"])

        self.assertEqual(set(groups), set(records))
        for record_id, spans in groups.items():
            spans.sort(key=lambda item: item["segment_ordinal"])
            cp_cursor = 0
            byte_cursor = 0
            for span in spans:
                self.assertEqual(span["decoded_field_codepoint_start"], cp_cursor)
                self.assertEqual(span["decoded_field_utf8_byte_start"], byte_cursor)
                self.assertGreater(span["decoded_field_codepoint_end"], cp_cursor)
                self.assertGreater(span["decoded_field_utf8_byte_end"], byte_cursor)
                self.assertEqual(
                    span["decoded_field_utf8_byte_length"],
                    span["decoded_field_utf8_byte_end"] - span["decoded_field_utf8_byte_start"],
                )
                cp_cursor = span["decoded_field_codepoint_end"]
                byte_cursor = span["decoded_field_utf8_byte_end"]
            self.assertEqual(cp_cursor, records[record_id]["decoded_field_codepoint_count"])
            self.assertEqual(byte_cursor, records[record_id]["decoded_field_utf8_byte_length"])

    def test_splitter_returns_explicit_contiguous_marker_ranges(self):
        spans = split_explicit_marker_segments("卦辭彖曰彖文象曰象文言曰文")
        self.assertEqual(
            [(span["candidate_layer"], span["codepoint_start"], span["codepoint_end"]) for span in spans],
            [
                ("pre_commentary_marker_text_candidate", 0, 2),
                ("tuan_marker_delimited_commentary_candidate", 2, 6),
                ("xiang_marker_delimited_commentary_candidate", 6, 9),
                ("wenyan_marker_delimited_commentary_candidate", 9, 13),
            ],
        )

    def test_report_does_not_claim_gold_rights_or_source_blob_offsets(self):
        self.assertEqual(self.report["source"]["blob_sha"], "f21bd5ab1edadc61ab4a9eb1c6b2953c99e1bece")
        self.assertEqual(self.report["summary"]["leading_symbol_anomaly_count"], 3)
        self.assertFalse(self.report["summary"]["source_file_byte_offsets_calculated"])
        self.assertFalse(self.report["policy"]["source_text_modified"])
        self.assertFalse(self.report["policy"]["gold_admitted"])
        self.assertFalse(self.report["policy"]["training_eligible"])

    def test_git_blob_hash_helper_and_mismatch_guard(self):
        raw = b"fixture"
        self.assertEqual(len(git_blob_sha1(raw)), 40)
        with self.assertRaisesRegex(ValueError, "SHA-1 mismatch"):
            build_zhouyi_ect_structure(raw, expected_blob_sha1="0" * 40)


if __name__ == "__main__":
    unittest.main()
