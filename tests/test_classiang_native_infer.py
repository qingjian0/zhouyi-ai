import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_infer import infer
from prototype.classiang_native_operator_model import NativeRelationalCompositionModel


class NativeInferenceCliTests(unittest.TestCase):
    def test_infer_loads_checkpoint_and_returns_auditable_candidate_trace(self):
        graph = SymbolGraph(
            evidence=(
                EvidenceRef("e1", "src", "family", "p.1", "CC-BY-4.0", True),
                EvidenceRef("e2", "src", "family", "p.2", "CC-BY-4.0", True),
            ),
            symbols=(
                Symbol("a", "classical", "agent", (("kind", "active"),), ("e1",)),
                Symbol("b", "classical", "object", (("kind", "passive"),), ("e2",)),
            ),
            relations=(
                Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("e1",)),
                Relation("r2", "constrains", (("source", "b"), ("target", "a")), ("e2",)),
            ),
        )
        with tempfile.TemporaryDirectory() as directory:
            graph_path = Path(directory) / "graph.json"
            checkpoint_path = Path(directory) / "model.json"
            graph_path.write_text(
                json.dumps(asdict(graph), ensure_ascii=False), encoding="utf-8",
            )
            model = NativeRelationalCompositionModel.initialize(
                graph, dimension=8, seed=13,
            )
            model.save(checkpoint_path)
            result = infer(
                graph_path=graph_path, checkpoint_path=checkpoint_path,
                relation_ids=("r1", "r2"), context=(),
            )
        self.assertEqual(result["ordered_relation_ids"], ["r1", "r2"])
        self.assertEqual(result["order_basis"], "explicit_inference_hypothesis")
        self.assertEqual(result["gold_status"], "not_gold")
        self.assertTrue(result["structural_path_complete"])
        self.assertEqual(set(result["evidence_ids"]), {"e1", "e2"})
        self.assertEqual(len(result["checkpoint_sha256"]), 64)
        self.assertEqual(len(result["graph_sha256"]), 64)

    def test_infer_requires_explicit_relation_order(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            infer(
                graph_path="unused-graph.json", checkpoint_path="unused-model.json",
                relation_ids=(),
            )


    def test_infer_rejects_single_relation_before_loading_files(self):
        with self.assertRaisesRegex(ValueError, "at least two"):
            infer(
                graph_path="unused-graph.json", checkpoint_path="unused-model.json",
                relation_ids=("r1",),
            )


if __name__ == "__main__":
    unittest.main()
