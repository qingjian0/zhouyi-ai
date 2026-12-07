from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from prototype.classical_core16_text_unit_inventory import (
    build_text_unit_inventory,
    git_blob_sha1,
)


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


class ClassicalCore16TextUnitInventoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.units = [
            json.loads(line)
            for line in (DATA / "classical_core16_text_unit_inventory_v1.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        cls.report = json.loads(
            (DATA / "classical_core16_text_unit_inventory_report_v1.json").read_text(encoding="utf-8")
        )

    def test_all_2880_units_have_stable_unique_locators(self):
        self.assertEqual(len(self.units), 2880)
        self.assertEqual(len({unit["unit_id"] for unit in self.units}), 2880)
        self.assertEqual(self.report["summary"]["text_units"], 2880)
        self.assertEqual(self.report["summary"]["source_records"], 645)

    def test_expected_native_unit_counts_are_preserved(self):
        expected = {
            "zhouyi_jing": 69, "laozi": 81, "daxue": 16, "zhongyong": 39,
            "lunyu": 512, "mengzi": 690, "shijing": 1319, "shangshu": 59,
            "liji": 50, "chunqiu": 12, "zhuangzi": 33,
        }
        actual = {}
        for unit in self.units:
            actual[unit["work_id"]] = actual.get(unit["work_id"], 0) + 1
        self.assertEqual(actual, expected)

    def test_locator_types_and_offsets_are_not_overclaimed(self):
        for unit in self.units:
            locator = unit["source"]["unit_locator"]
            self.assertIn(locator["type"], {"json_pointer", "jsonl_field"})
            self.assertIsNone(unit["source_file_byte_offsets"])
            self.assertGreaterEqual(unit["decoded_field_utf8_byte_length"], 0)
            self.assertEqual(unit["text_layer"], "unclassified")
            self.assertEqual(unit["admission"]["gold_status"], "not_reviewed")
            self.assertFalse(unit["admission"]["training_eligible"])
            self.assertNotIn("text", unit)

    def test_shijing_keeps_poem_stanza_hierarchy(self):
        shijing = [unit for unit in self.units if unit["work_id"] == "shijing"]
        self.assertEqual(len(shijing), 1319)
        self.assertTrue(all(unit["native_unit_type"] == "poem_stanza" for unit in shijing))
        self.assertTrue(all(unit["structure"]["title"] for unit in shijing))
        self.assertTrue(all(unit["structure"]["chapter"] for unit in shijing))
        self.assertTrue(all(unit["structure"]["section"] for unit in shijing))

    def test_builder_verifies_git_blob_and_builds_jsonl_and_json_locators(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            jsonl_path = root / "fixture" / "jsonl" / "sample.jsonl"
            jsonl_path.parent.mkdir(parents=True)
            jsonl_raw = (json.dumps({"id": "r1", "text": "道可道"}, ensure_ascii=False) + "\n").encode("utf-8")
            jsonl_path.write_bytes(jsonl_raw)
            json_path = root / "fixture" / "json" / "sample.json"
            json_path.parent.mkdir(parents=True)
            json_raw = json.dumps(
                [{"chapter": "篇一", "paragraphs": ["甲文", "乙文"]}],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
            json_path.write_bytes(json_raw)
            rows = [
                {
                    "work_id": "jsonl_work", "work_title": "JSONL test", "text_unit_count": 1,
                    "catalog_status": "source_unverified",
                    "source": {
                        "repository": "fixture", "commit": "a" * 40, "path": "jsonl/sample.jsonl",
                        "blob_sha": git_blob_sha1(jsonl_raw), "format": "jsonl",
                    },
                },
                {
                    "work_id": "json_work", "work_title": "JSON test", "text_unit_count": 2,
                    "catalog_status": "source_unverified",
                    "source": {
                        "repository": "fixture", "commit": "b" * 40, "path": "json/sample.json",
                        "blob_sha": git_blob_sha1(json_raw), "format": "json",
                    },
                },
            ]
            units, report = build_text_unit_inventory(rows, root)
            self.assertEqual(len(units), 3)
            jsonl_unit = next(unit for unit in units if unit["work_id"] == "jsonl_work")
            json_unit = next(unit for unit in units if unit["work_id"] == "json_work")
            self.assertEqual(jsonl_unit["source"]["unit_locator"], {
                "type": "jsonl_field", "line": 1, "field_pointer": "/text"
            })
            self.assertEqual(json_unit["source"]["unit_locator"], {
                "type": "json_pointer", "pointer": "/0/paragraphs/0"
            })
            self.assertEqual(report["summary"]["text_units"], 3)

            rows[0]["source"]["blob_sha"] = "0" * 40
            with self.assertRaisesRegex(ValueError, "Git blob SHA mismatch"):
                build_text_unit_inventory(rows[:1], root)


if __name__ == "__main__":
    unittest.main()
