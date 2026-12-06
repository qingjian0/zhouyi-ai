import unittest

try:
    import torch
except ImportError:
    torch = None

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.classiang_native_parallel import (
    ParallelSparseHyperedgeModel,
    WeakCompositionExample,
)

if torch is not None:
    from prototype.classiang_native_language import NativeClassiangLanguageModel, NativeLanguageConfig
    from prototype.classiang_native_weak_adapter import (
        NativeClassiangWeakBridge,
        _feature_count,
        fit_native_classiang_weak_bridge,
        predict_native_classiang_weak_query,
    )


def weak_bridge_fixture():
    evidence = (
        EvidenceRef("we1", "weak-src", "weak-family", "book:p1", "CC0-1.0", False),
        EvidenceRef("we2", "weak-src", "weak-family", "book:p1", "CC0-1.0", False),
    )
    symbols = (
        Symbol("a", "natural", "agent", (("kind", "active"),), ("we1",)),
        Symbol("b", "natural", "object", (("kind", "passive"),), ("we1",)),
        Symbol("c", "natural", "agent", (("kind", "active"),), ("we2",)),
        Symbol("d", "natural", "state", (("kind", "changed"),), ("we2",)),
    )
    relations = (
        Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("we1",)),
        Relation("r2", "transforms", (("source", "c"), ("target", "d")), ("we2",)),
    )
    return SymbolGraph(evidence, symbols, relations)


def weak_bridge_example(example_id, label, confidence):
    return WeakCompositionExample(
        example_id=example_id,
        relation_ids=("r1", "r2"),
        evidence_ids=("we1", "we2"),
        context=(),
        label=label,
        confidence=confidence,
        annotation_status="weak",
        source_id="weak-src",
        source_locator="book:p1",
        source_family_id="weak-family",
        group_id=f"group-{example_id}",
        generator_version="weak-rules-v1",
        source_repository="fixture://weak-corpus",
        source_revision="fixture-rev",
        corpus_manifest_sha256="d" * 64,
        license_id="CC0-1.0",
        training_permitted=True,
        attribution_required=False,
        share_alike_required=False,
    )


@unittest.skipUnless(torch is not None, "optional PyTorch model extra is not installed")
class NativeClassiangWeakBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(211)
        self.graph = weak_bridge_fixture()
        self.examples = (
            weak_bridge_example("weak-positive", 1, 0.9),
            weak_bridge_example("weak-negative", 0, 0.6),
        )
        self.legacy = ParallelSparseHyperedgeModel.initialize(
            self.graph, dimension=4, max_order=2, seed=223, require_reviewed=False,
        )
        self.legacy.fit_weak(
            self.graph, self.examples, epochs=1, learning_rate=0.01, seed=227,
        )
        self.language = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                vocab_size=259, d_model=8, n_layers=1,
                num_classiang_slots=2, max_seq_len=24, dropout=0.0,
            )
        )
        self.adapter = NativeClassiangWeakBridge(
            self.language, feature_count=_feature_count(self.legacy),
        )

    def test_weak_fit_trains_bridge_but_freezes_shared_language_workspace(self):
        language_before = {
            key: value.detach().clone()
            for key, value in self.language.state_dict().items()
        }
        projection_before = self.adapter.feature_projection.weight.detach().clone()
        losses = fit_native_classiang_weak_bridge(
            self.adapter, self.graph, self.legacy, self.examples,
            epochs=2, learning_rate=0.01, seed=229,
        )
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in losses))
        self.assertEqual(self.adapter.weak_trained_examples, 2)
        self.assertNotEqual(
            self.adapter.feature_projection.weight.detach().tolist(),
            projection_before.tolist(),
        )
        for key, value in self.language.state_dict().items():
            self.assertTrue(torch.equal(value, language_before[key]), key)
        self.assertTrue(all(parameter.grad is None for parameter in self.language.parameters()))
        self.assertEqual(self.adapter.training_provenance["gold_status"], "not_gold")
        self.assertEqual(self.adapter.training_provenance["annotation_status"], "weak_only")
        self.assertEqual(self.adapter.training_provenance["license_id"], "CC0-1.0")

    def test_weak_query_uses_shared_workspace_and_remains_not_gold(self):
        fit_native_classiang_weak_bridge(
            self.adapter, self.graph, self.legacy, self.examples,
            epochs=1, learning_rate=0.01, seed=233,
        )
        result = predict_native_classiang_weak_query(
            self.adapter, self.graph, self.legacy,
            NativeCompositionQuery(("r2", "r1")),
        )
        self.assertEqual(result["ordered_relation_ids"], ["r2", "r1"])
        self.assertEqual(result["gold_status"], "not_gold")
        self.assertEqual(result["annotation_status"], "weak_only")
        self.assertEqual(result["model_type"], "zhouyi-classiang-weak-shared-workspace-bridge-v1")
        self.assertAlmostEqual(sum(result["probabilities"].values()), 1.0, places=6)

    def test_bridge_rejects_mixed_license_cohorts(self):
        from dataclasses import replace
        mixed = (
            self.examples[0],
            replace(
                self.examples[1],
                license_id="CC-BY-SA-4.0",
                attribution_required=True,
                share_alike_required=True,
            ),
        )
        with self.assertRaisesRegex(ValueError, "one isolated license cohort"):
            fit_native_classiang_weak_bridge(
                self.adapter, self.graph, self.legacy, mixed, epochs=1,
            )

    def test_bridge_rejects_gold_trained_legacy_model(self):
        self.legacy.trained_examples = 1
        with self.assertRaisesRegex(ValueError, "Gold-trained"):
            fit_native_classiang_weak_bridge(
                self.adapter, self.graph, self.legacy, self.examples, epochs=1,
            )

    def test_bridge_rejects_examples_without_explicit_training_permission(self):
        from dataclasses import replace
        denied = (
            self.examples[0],
            replace(self.examples[1], training_permitted=False),
        )
        with self.assertRaisesRegex(ValueError, "explicit training permission"):
            fit_native_classiang_weak_bridge(
                self.adapter, self.graph, self.legacy, denied, epochs=1,
            )

    def test_bridge_rejects_invalid_example_types_before_reading_metadata(self):
        with self.assertRaisesRegex(TypeError, "WeakCompositionExample only"):
            fit_native_classiang_weak_bridge(
                self.adapter, self.graph, self.legacy, (object(),), epochs=1,
            )


if __name__ == "__main__":
    unittest.main()
