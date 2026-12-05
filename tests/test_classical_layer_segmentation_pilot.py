from __future__ import annotations

import json
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "data" / "classical_layer_segmentation_pilot_v1.json"


class ClassicalLayerSegmentationPilotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = json.loads(PILOT.read_text(encoding="utf-8"))

    def test_pilot_is_limited_to_two_pinned_witnesses(self) -> None:
        witnesses = self.data["witnesses"]
        self.assertEqual(
            {item["work_id"] for item in witnesses},
            {"taixuan_jing", "jing_shi_yi_zhuan"},
        )
        for item in witnesses:
            self.assertRegex(item["commit"], re.compile(r"^[0-9a-f]{40}$"))
            self.assertRegex(item["blob_sha"], re.compile(r"^[0-9a-f]{40}$"))

    def test_mixed_layers_are_not_misrepresented_as_fully_segmented(self) -> None:
        for witness in self.data["witnesses"]:
            self.assertFalse(witness["admission"]["layer_segmentation_complete"])
            for observation in witness["observations"]:
                if observation["provisional_layer"] == "mixed_base_text_and_commentary":
                    self.assertEqual(
                        observation["segmentation_status"],
                        "requires_subline_or_byte_spans",
                    )

    def test_pilot_never_modifies_or_admits_source_text(self) -> None:
        self.assertTrue(self.data["policy"]["source_text_immutable"])
        for witness in self.data["witnesses"]:
            admission = witness["admission"]
            self.assertFalse(admission["source_text_modified"])
            self.assertFalse(admission["gold_admitted"])
            self.assertFalse(admission["training_eligible"])


if __name__ == "__main__":
    unittest.main()
