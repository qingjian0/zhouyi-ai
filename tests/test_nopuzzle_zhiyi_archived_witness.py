"""Integrity tests for the pinned NoPuzzle/zhiyi Zhouyi text witness.

These tests establish archive integrity and structural completeness only. They
do not authenticate a historical edition, prove transcription correctness,
or grant training-use rights.
"""
from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE_DIR = ROOT / "data" / "external" / "cc-by-sa-4.0" / "nopuzzle-zhiyi"
SCRIPTURE_PATH = SOURCE_DIR / "classical-text.json"
WINGS_PATH = SOURCE_DIR / "classical-wings.json"
NOTICE_PATH = SOURCE_DIR / "SOURCE-NOTICE.md"

UPSTREAM_COMMIT = "9c88a30a2f625286fa8bae5127d16765199cf917"
EXPECTED_SCRIPTURE_BLOB = "3e4d207f65d444d4b4cbf5ca86dedc3430d3ab6d"
EXPECTED_WINGS_BLOB = "e03f84205989972509e361f789509111345f46b2"
CC_BY_SA_URL = "https://creativecommons.org/licenses/by-sa/4.0/"


def read_json(path: Path) -> tuple[bytes, dict]:
    raw = path.read_bytes()
    return raw, json.loads(raw.decode("utf-8"))


def git_blob_sha1(raw: bytes) -> str:
    """Return the Git SHA-1 for a blob without invoking Git or the network."""
    header = b"blob " + str(len(raw)).encode("ascii") + b"\0"
    return hashlib.sha1(header + raw).hexdigest()


class NoPuzzleZhouyiWitnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.scripture_bytes, cls.scripture = read_json(SCRIPTURE_PATH)
        cls.wings_bytes, cls.wings = read_json(WINGS_PATH)
        cls.notice = NOTICE_PATH.read_text(encoding="utf-8")

    def test_pinned_upstream_blob_identity_and_attribution(self) -> None:
        self.assertEqual(git_blob_sha1(self.scripture_bytes), EXPECTED_SCRIPTURE_BLOB)
        self.assertEqual(git_blob_sha1(self.wings_bytes), EXPECTED_WINGS_BLOB)
        self.assertIn(UPSTREAM_COMMIT, self.notice)
        self.assertIn(EXPECTED_SCRIPTURE_BLOB, self.notice)
        self.assertIn(EXPECTED_WINGS_BLOB, self.notice)
        self.assertIn("NoPuzzle/zhiyi", self.notice)
        self.assertIn(CC_BY_SA_URL, self.notice)
        self.assertIn("CC BY-SA 4.0", self.notice)

    def test_scripture_has_64_complete_hexagrams_and_384_lines(self) -> None:
        records = self.scripture["records"]
        self.assertEqual(len(records), 64)
        self.assertEqual([record["id"] for record in records], list(range(1, 65)))
        self.assertEqual(sum(len(record["lineTexts"]) for record in records), 384)
        self.assertTrue(all(len(record["lineTexts"]) == 6 for record in records))
        self.assertEqual(
            len({record["revisionId"] for record in records}), 64
        )
        for record in records:
            self.assertIn(
                f"oldid={record['revisionId']}", record["revisionUrl"]
            )
            self.assertEqual(record["review"]["status"], "source-recorded")

    def test_wings_keep_64_hexagrams_and_five_treatises_separate(self) -> None:
        hexagrams = self.wings["hexagrams"]
        treatises = self.wings["treatises"]
        self.assertEqual(len(hexagrams), 64)
        self.assertEqual(len(treatises), 5)
        self.assertEqual(len({record["revisionId"] for record in hexagrams}), 64)

        treatise_revision_ids = set()
        for treatise in treatises:
            self.assertTrue(treatise["pages"])
            page_revision_ids = set()
            for page in treatise["pages"]:
                page_revision_ids.add(page["revisionId"])
                self.assertIn(
                    f"oldid={page['revisionId']}", page["revisionUrl"]
                )
                self.assertEqual(page["review"]["status"], "source-recorded")
            self.assertEqual(len(page_revision_ids), 1)
            treatise_revision_ids.update(page_revision_ids)

        # 64 hexagram pages plus five treatise source pages = 69 unique pages.
        all_page_revision_ids = {
            record["revisionId"] for record in hexagrams
        } | treatise_revision_ids
        self.assertEqual(len(treatise_revision_ids), 5)
        self.assertEqual(len(all_page_revision_ids), 69)

    def test_both_assets_are_explicitly_candidates_not_gold(self) -> None:
        for asset in (self.scripture, self.wings):
            self.assertEqual(asset["schemaVersion"], 1)
            self.assertIn("source", asset)
            self.assertEqual(
                asset["source"]["licenseUrl"], CC_BY_SA_URL
            )
        self.assertIn("Gold admission: **false**", self.notice)
        self.assertIn("Training eligibility: **false**", self.notice)
        self.assertIn("M1: candidate-only, layer-separated evidence staging", self.notice)
        self.assertIn("M2 spans and Gold admission are not performed", self.notice)
        self.assertIn("critical-edition status: **not claimed**", self.notice.lower())


if __name__ == "__main__":
    unittest.main()
