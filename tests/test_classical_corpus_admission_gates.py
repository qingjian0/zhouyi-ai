from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def read_json(name: str) -> dict:
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class ClassicalCorpusAdmissionGateTests(unittest.TestCase):
    """Regression tests: source discovery must never imply Gold/training admission."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.core = read_json("classical_core16_source_map_v1.json")
        cls.integrity = read_json("classical_core16_integrity_report_v1.json")
        cls.supplement = read_json("yixiang_supplement_source_candidates_v1.json")
        cls.structure = read_json("classical_text_structure_audit_2026-12-05.json")

    def test_core16_is_exactly_sixteen_candidate_works(self) -> None:
        self.assertEqual(self.core["decision"]["core_count"], 16)
        self.assertEqual(len(self.core["works"]), 16)
        self.assertEqual(self.integrity["summary"]["works_checked"], 16)
        self.assertEqual(self.integrity["summary"]["paths_found"], 16)
        self.assertEqual(self.integrity["summary"]["parse_valid"], 16)

    def test_every_core_source_commit_is_pinned_and_no_work_is_admitted(self) -> None:
        for repository in self.core["source_repositories"]:
            self.assertRegex(repository["commit"], re.compile(r"^[0-9a-f]{40}$"))
        for work in self.core["works"]:
            self.assertNotEqual(work.get("admission_status"), "admitted")
            self.assertIn("candidate", work.get("status", "candidate").lower())
        policy = self.core["admission_policy"]
        self.assertFalse(policy["gold_admitted"])
        self.assertFalse(policy["training_eligible"])
        self.assertTrue(policy["rights_review_required"])
        self.assertTrue(policy["edition_and_textual_layer_review_required"])

    def test_core16_integrity_report_does_not_overstate_provenance_or_rights(self) -> None:
        summary = self.integrity["summary"]
        self.assertEqual(summary["source_edition_verified"], 0)
        self.assertEqual(summary["rights_verified"], 0)
        self.assertEqual(summary["admitted"], 0)
        self.assertEqual(len(self.integrity["works"]), 16)
        self.assertTrue(
            all(item["admission_status"].startswith("blocked_")
                for item in self.integrity["works"])
        )

    def test_yixiang_candidates_keep_metadata_conflicts_and_rights_blockers(self) -> None:
        state = self.supplement["global_status"]
        self.assertEqual(state["fixed_git_text_candidates"], 3)
        self.assertEqual(state["source_metadata_conflict_count"], 1)
        self.assertEqual(state["rights_receipts"], 0)
        self.assertEqual(state["gold_admitted"], 0)
        self.assertEqual(state["training_eligible"], 0)
        by_title = {item["title"]: item for item in self.supplement["candidates"]}
        self.assertIn("HFL/ZTDZ", " ".join(by_title["皇極經世"]["notes"]))
        self.assertIn("太玄經", by_title)
        self.assertIn("京氏易傳", by_title)

    def test_structure_audit_preserves_raw_text_and_blocks_premature_admission(self) -> None:
        summary = self.structure["summary"]
        self.assertTrue(summary["source_text_fetched"])
        self.assertFalse(summary["source_text_modified"])
        self.assertFalse(summary["layer_segmentation_complete"])
        self.assertFalse(summary["edition_to_facsimile_match_verified"])
        self.assertFalse(summary["rights_verified"])
        self.assertEqual(summary["gold_admitted"], 0)
        self.assertEqual(summary["training_eligible"], 0)
        self.assertEqual(len(self.structure["files"]), 15)


if __name__ == "__main__":
    unittest.main()
