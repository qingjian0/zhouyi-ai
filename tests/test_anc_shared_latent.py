import unittest

import torch

from prototype.anc_shared_latent import (
    ANCSharedLatentBridge,
    anc_joint_structure_loss,
)
from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_language import (
    NativeClassiangLanguageModel,
    NativeLanguageConfig,
)


def graph(name: str, *, reviewed: bool = True) -> SymbolGraph:
    evidence = (EvidenceRef(
        f"evidence:{name}", f"source:{name}", f"family:{name}",
        "section:1", "CC-BY-4.0", reviewed,
    ),)
    symbols = (
        Symbol(
            f"{name}:agent", "mechanics", "entity",
            (("kind", "agent"),), (f"evidence:{name}",),
        ),
        Symbol(
            f"{name}:object", "mechanics", "entity",
            (("kind", "object"),), (f"evidence:{name}",),
        ),
    )
    relations = (
        Relation(
            f"{name}:acts", "transfers",
            (("source", f"{name}:agent"), ("target", f"{name}:object")),
            (f"evidence:{name}",), ("force-applied",), ("laboratory",),
        ),
    )
    return SymbolGraph(evidence, symbols, relations)


class ANCSharedLatentBridgeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)
        self.model = NativeClassiangLanguageModel(NativeLanguageConfig(
            d_model=16, n_layers=1, num_classiang_slots=2, max_seq_len=8,
        ))
        self.bridge = ANCSharedLatentBridge(16)

    def test_joint_objective_backpropagates_into_text_and_graph_paths(self):
        tokens = torch.tensor([
            [1, 65, 66, 2],
            [1, 67, 68, 2],
        ])
        output = self.model(tokens)
        loss = anc_joint_structure_loss(
            self.model, output, (graph("alpha"), graph("beta")), self.bridge,
        )
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(self.model.structure_projection.weight.grad)
        self.assertIsNotNone(self.bridge.records.embedding.weight.grad)
        self.assertTrue(torch.isfinite(
            self.bridge.records.embedding.weight.grad
        ).all())

    def test_graph_encoder_preserves_batch_and_latent_width(self):
        encoded = self.bridge((graph("alpha"), graph("beta")))
        self.assertEqual(tuple(encoded.shape), (2, 16))
        self.assertTrue(torch.isfinite(encoded).all())

    def test_graph_latent_is_invariant_to_sample_specific_ids(self):
        left = self.bridge((graph("alpha"),))
        right = self.bridge((graph("gamma"),))
        self.assertTrue(torch.allclose(left, right, atol=1e-7, rtol=0.0))

    def test_role_assignment_changes_graph_latent(self):
        original = graph("alpha")
        relation = original.relations[0]
        reversed_graph = SymbolGraph(
            original.evidence,
            original.symbols,
            (Relation(
                relation.relation_id, relation.relation_type,
                (("source", "alpha:object"), ("target", "alpha:agent")),
                relation.evidence_ids, relation.conditions, relation.context,
            ),),
        )
        left = self.bridge((original,))
        right = self.bridge((reversed_graph,))
        self.assertFalse(torch.allclose(left, right, atol=1e-6, rtol=1e-6))

    def test_unreviewed_graph_is_rejected_before_encoding(self):
        with self.assertRaisesRegex(ValueError, "unreviewed evidence"):
            self.bridge((graph("alpha", reviewed=False), graph("beta")))

    def test_joint_loss_rejects_single_pair_batch(self):
        tokens = torch.tensor([[1, 65, 2]])
        output = self.model(tokens)
        with self.assertRaisesRegex(ValueError, "at least two"):
            anc_joint_structure_loss(
                self.model, output, (graph("alpha"),), self.bridge,
            )

    def test_width_and_graph_input_contracts(self):
        with self.assertRaisesRegex(ValueError, "width"):
            ANCSharedLatentBridge(4)
        with self.assertRaisesRegex(ValueError, "non-empty"):
            self.bridge(())


if __name__ == "__main__":
    unittest.main()
