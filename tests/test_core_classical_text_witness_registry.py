"""Integrity and identity tests for the core Zhouyi/Laozi text registry."""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REGISTRY_PATH = ROOT / "data" / "core_classical_text_witness_registry_v1.json"
ECT_PATH = ROOT / "data" / "external" / "cc-by-sa-4.0" / "ect-krp-laozi" / "KR5c0057.jsonl"
ECT_NOTICE = ECT_PATH.parent / "SOURCE-NOTICE.md"
EXPECTED_ECT_BLOB = "14650e9bb1eda1fcf4d17d3e0c49012cab78b5a5"


def git_blob_sha1(raw: bytes) -> str:
    header = b"blob " + str(len(raw)).encode("ascii") + b"\0"
    return hashlib.sha1(header + raw).hexdigest()


class CoreClassicalTextWitnessRegistryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.registry = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        cls.works = {
            item["canonical_work_id"]: item
            for item in cls.registry["canonical_works"]
        }

    def test_core_works_and_witness_ids_are_distinct(self) -> None:
        self.assertEqual(set(self.works), {"zhouyi", "laozi"})
        self.assertEqual(self.works["laozi"]["aliases"]["daodejing"], "laozi")
        families = [
            family
            for work in self.registry["canonical_works"]
            for family in work["source_families"]
        ]
        family_ids = [family["source_family_id"] for family in families]
        witness_ids = [family["witness_id"] for family in families]
        self.assertEqual(len(family_ids), len(set(family_ids)))
        self.assertEqual(len(witness_ids), len(set(witness_ids)))

    def test_multiple_early_laozi_witnesses_are_not_collapsed(self) -> None:
        ids = {
            family["source_family_id"]
            for family in self.works["laozi"]["source_families"]
        }
        self.assertTrue({"mawangdui_laozi_a", "mawangdui_laozi_b"} <= ids)
        self.assertTrue({
            "guodian_laozi_a", "guodian_laozi_b", "guodian_laozi_c"
        } <= ids)

    def test_mawangdui_a_and_b_have_separate_pinned_text_revisions(self) -> None:
        families = {
            family["source_family_id"]: family
            for family in self.works["laozi"]["source_families"]
        }
        self.assertEqual(
            families["mawangdui_laozi_a"]["upstream"]["revision_id"], 11135289
        )
        self.assertEqual(
            families["mawangdui_laozi_b"]["upstream"]["revision_id"], 11135282
        )
        self.assertNotEqual(
            families["mawangdui_laozi_a"]["upstream"]["revision_id"],
            families["mawangdui_laozi_b"]["upstream"]["revision_id"],
        )
        for key in ("mawangdui_laozi_a", "mawangdui_laozi_b"):
            family = families[key]
            self.assertEqual(family["status"], "pinned_text_revision_not_yet_archived")
            self.assertEqual(family["text_assets"], [])
            self.assertFalse(family["gold_admitted"])
            self.assertFalse(family["training_eligible"])

    def test_guodian_laozi_three_groups_have_distinct_pinned_text_segments(self) -> None:
        families = {
            family["source_family_id"]: family
            for family in self.works["laozi"]["source_families"]
        }
        expected = {
            "guodian_laozi_a": ("section A / 甲", 39),
            "guodian_laozi_b": ("section B / 乙", 18),
            "guodian_laozi_c": ("section C / 丙", 14),
        }
        for key, (segment, strip_count) in expected.items():
            family = families[key]
            self.assertEqual(family["status"], "pinned_machine_readable_text_revision_not_yet_archived")
            self.assertEqual(family["upstream"]["revision_id"], 1705904)
            self.assertEqual(family["upstream"]["license"], "CC-BY-SA-4.0")
            self.assertEqual(family["upstream"]["segment"], segment)
            self.assertEqual(family["upstream"]["strip_count"], strip_count)
            self.assertEqual(family["text_assets"], [])
            self.assertFalse(family["gold_admitted"])
            self.assertFalse(family["training_eligible"])

    def test_archived_ect_krp_text_is_byte_exact_and_complete(self) -> None:
        raw = ECT_PATH.read_bytes()
        self.assertEqual(git_blob_sha1(raw), EXPECTED_ECT_BLOB)
        self.assertIn(EXPECTED_ECT_BLOB, ECT_NOTICE.read_text(encoding="utf-8"))
        rows = [json.loads(line) for line in raw.decode("utf-8").splitlines() if line]
        self.assertEqual(len(rows), 81)
        self.assertEqual(
            [row["id"] for row in rows],
            [f"KR5c0057_{index:03d}" for index in range(1, 82)],
        )
        self.assertTrue(all(isinstance(row["text"], str) and row["text"] for row in rows))

    def test_all_archived_asset_paths_exist_and_are_not_auto_admitted(self) -> None:
        for work in self.registry["canonical_works"]:
            for family in work["source_families"]:
                self.assertFalse(family.get("gold_admitted", False))
                self.assertFalse(family.get("training_eligible", False))
                for asset in family.get("text_assets", []):
                    self.assertTrue((ROOT / asset).is_file(), asset)


if __name__ == "__main__":
    unittest.main()
