import unittest

try:
    import torch
except ImportError:
    torch = None

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.classiang_native_interop import build_native_interop_exchange
from prototype.cpg_interop import EvidenceSplit

if torch is not None:
    from prototype.classiang_native_foundation import NativeStructureEncoder
    from prototype.classiang_native_language import NativeClassiangLanguageModel, NativeLanguageConfig
    from prototype.classiang_native_joint import (
        NativeClassiangJointInferenceAdapter,
        TorchNativeStructureEncoder,
    )


def make_graph():
    evidence = (
        EvidenceRef("e1", "source-a", "family-a", "p.1", "CC0-1.0", True),
        EvidenceRef("e2", "source-a", "family-a", "p.2", "CC0-1.0", True),
    )
    symbols = (
        Symbol("a", "classical", "agent", (("kind", "active"),), ("e1",)),
        Symbol("b", "classical", "object", (("kind", "passive"),), ("e2",)),
    )
    relations = (
        Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("e1",)),
        Relation("r2", "constrains", (("source", "b"), ("target", "a")), ("e2",)),
    )
    return SymbolGraph(evidence, symbols, relations)


@unittest.skipUnless(torch is not None, "optional PyTorch model extra is not installed")
class NativeJointInferenceAdapterTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)
        self.graph = make_graph()
        encoder = NativeStructureEncoder.initialize(
            self.graph, dimension=8, max_order=2, seed=103,
        )
        self.structure_model = TorchNativeStructureEncoder(encoder, output_dimension=8)
        self.language_model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                vocab_size=259, d_model=8, n_layers=1,
                num_classiang_slots=2, max_seq_len=24, dropout=0.0,
            )
        )
        self.adapter = NativeClassiangJointInferenceAdapter(
            self.language_model, self.structure_model, confidence_threshold=0.0,
        )

    def test_unlabelled_query_uses_shared_core_and_builds_cpg_interop_exchange(self):
        query = NativeCompositionQuery(("r1", "r2"))
        prediction = self.adapter.predict_query(self.graph, query)
        self.assertEqual(prediction["ordered_relation_ids"], ["r1", "r2"])
        self.assertEqual(prediction["gold_status"], "not_gold")
        self.assertTrue(prediction["shared_core_used_for_structure_prediction"])
        self.assertEqual(prediction["evidence_ids"], ["e1", "e2"])
        self.assertAlmostEqual(sum(prediction["probabilities"].values()), 1.0, places=6)

        exchange = build_native_interop_exchange(
            self.adapter, self.graph, query,
            query_id="joint-inference-query",
            scope="joint-inference-test",
            episode_id="episode-joint-inference",
            learner_track="classiang-native-joint",
            split=EvidenceSplit.SUPPORT,
        )
        self.assertEqual(exchange.prediction["ordered_relation_ids"], ["r1", "r2"])
        self.assertTrue(exchange.commit.model_version.startswith(
            self.adapter.model_type + "@sha256:"
        ))
        self.assertEqual(exchange.inference.evidence_refs, ("e1", "e2"))

    def test_query_order_is_preserved_without_gold_admission(self):
        query = NativeCompositionQuery(("r2", "r1"))
        encoded = self.structure_model.encode_query(self.graph, query)
        self.assertEqual(query.ordered_relation_ids, ("r2", "r1"))
        self.assertEqual(tuple(encoded["logits"].shape), (1, 3))
        self.assertEqual(tuple(encoded["structure_vectors"].shape), (1, 8))

    def test_model_identity_changes_when_shared_structure_projection_changes(self):
        before = self.adapter.to_dict()["structure_state_sha256"]
        with torch.no_grad():
            self.structure_model.alignment_projection.weight.add_(0.01)
        after = self.adapter.to_dict()["structure_state_sha256"]
        self.assertNotEqual(before, after)

    def test_prediction_abstains_when_confidence_threshold_is_unreachable(self):
        adapter = NativeClassiangJointInferenceAdapter(
            self.language_model, self.structure_model, confidence_threshold=1.0,
        )
        result = adapter.predict_query(
            self.graph, NativeCompositionQuery(("r1", "r2")),
        )
        if result["confidence"] < 1.0:
            self.assertEqual(result["decision_status"], "abstained")
            self.assertIsNone(result["decision"])
            self.assertEqual(result["abstention_reason"], "LOW_PREDICTIVE_CONFIDENCE")


if __name__ == "__main__":
    unittest.main()
