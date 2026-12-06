import unittest

try:
    import torch
except ImportError:
    torch = None

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_operator_model import NativeCompositionQuery

if torch is not None:
    from prototype.classiang_native_foundation import NativeStructureEncoder
    from prototype.classiang_native_language import NativeClassiangLanguageModel, NativeLanguageConfig
    from prototype.classiang_native_joint import (
        NativeClassiangJointInferenceAdapter,
        TorchNativeStructureEncoder,
    )


def make_nonadjacent_graph():
    evidence = tuple(
        EvidenceRef(f"e-{letter}", f"source-{letter}", f"family-{letter}",
                    f"section-{letter}", "CC0-1.0", True)
        for letter in "abcde"
    )
    symbols = tuple(
        Symbol(f"symbol-{letter}", "classical", "concept",
               (("position", letter),), (f"e-{letter}",))
        for letter in "abcde"
    )
    relations = tuple(
        Relation(
            f"r-{letter}", f"relation-{letter}",
            (("source", f"symbol-{letter}"),
             ("target", f"symbol-{letter}")),
            (f"e-{letter}",),
        )
        for letter in "abcde"
    )
    return SymbolGraph(evidence=evidence, symbols=symbols, relations=relations)


@unittest.skipUnless(torch is not None, "optional PyTorch model extra is not installed")
class NativeNonAdjacentCompositionContractTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(211)
        self.graph = make_nonadjacent_graph()
        encoder = NativeStructureEncoder.initialize(
            self.graph, dimension=8, max_order=3, seed=223,
        )
        self.structure_model = TorchNativeStructureEncoder(
            encoder, output_dimension=8,
        )
        self.language_model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                vocab_size=259, d_model=8, n_layers=1,
                num_classiang_slots=3, max_seq_len=24, dropout=0.0,
            )
        )
        self.adapter = NativeClassiangJointInferenceAdapter(
            self.language_model, self.structure_model,
            confidence_threshold=0.0,
        )

    def test_nonadjacent_relation_ids_compose_without_inserting_missing_slots(self):
        # a-c-e is deliberately non-adjacent: b and d exist in the graph but
        # are not part of the query. The query must not silently become a-b-c.
        query = NativeCompositionQuery(("r-a", "r-c", "r-e"))
        encoded = self.structure_model.encode_query(self.graph, query)

        self.assertEqual(tuple(encoded["logits"].shape), (1, 3))
        self.assertEqual(tuple(encoded["structure_vectors"].shape), (1, 8))
        self.assertEqual(tuple(encoded["vocabulary_coverage"].shape), (1,))

        prediction = self.adapter.predict_query(self.graph, query)
        self.assertEqual(prediction["ordered_relation_ids"], ["r-a", "r-c", "r-e"])
        self.assertEqual(prediction["evidence_ids"], ["e-a", "e-c", "e-e"])
        self.assertEqual(prediction["gold_status"], "not_gold")
        self.assertTrue(prediction["shared_core_used_for_structure_prediction"])

    def test_nonadjacent_order_is_explicit_and_not_canonicalized(self):
        forward = NativeCompositionQuery(("r-a", "r-c", "r-e"))
        reverse = NativeCompositionQuery(("r-e", "r-c", "r-a"))

        forward_encoded = self.structure_model.encode_query(self.graph, forward)
        reverse_encoded = self.structure_model.encode_query(self.graph, reverse)

        self.assertEqual(forward.ordered_relation_ids, ("r-a", "r-c", "r-e"))
        self.assertEqual(reverse.ordered_relation_ids, ("r-e", "r-c", "r-a"))
        self.assertEqual(tuple(forward_encoded["structure_vectors"].shape), (1, 8))
        self.assertEqual(tuple(reverse_encoded["structure_vectors"].shape), (1, 8))

    def test_query_rejects_repeated_or_unknown_nonadjacent_members(self):
        with self.assertRaisesRegex(ValueError, "cannot repeat"):
            NativeCompositionQuery(("r-a", "r-c", "r-a")).validate(self.graph)
        with self.assertRaisesRegex(ValueError, "unknown relation ID"):
            NativeCompositionQuery(("r-a", "r-x", "r-e")).validate(self.graph)


if __name__ == "__main__":
    unittest.main()
