import unittest

import torch

from prototype.anc_shared_latent import ANCSharedLatentBridge
from prototype.anc_shared_latent_training import (
    evaluate_structure_retrieval,
    joint_training_step,
)
from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_language import NativeClassiangLanguageModel, NativeLanguageConfig


def graph(name):
    evidence = (EvidenceRef(f"e:{name}", f"s:{name}", f"f:{name}", "loc:1", "CC-BY-4.0", True),)
    symbols = (
        Symbol(f"{name}:a", "physics", "entity", (("kind", "agent"),), (f"e:{name}",)),
        Symbol(f"{name}:b", "physics", "entity", (("kind", "object"),), (f"e:{name}",)),
    )
    relations = (Relation(
        f"{name}:r", "transfer",
        (("source", f"{name}:a"), ("target", f"{name}:b")),
        (f"e:{name}",), ("powered",), ("lab",),
    ),)
    return SymbolGraph(evidence, symbols, relations)


class ANCSharedLatentTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(777)
        self.model = NativeClassiangLanguageModel(NativeLanguageConfig(
            d_model=16, n_layers=1, num_classiang_slots=2, max_seq_len=8,
        ))
        self.bridge = ANCSharedLatentBridge(16)
        self.optimizer = torch.optim.AdamW(
            list(self.model.parameters()) + list(self.bridge.parameters()), lr=1e-3,
        )
        self.tokens = torch.tensor([[1, 65, 66, 2], [1, 67, 68, 2]])
        self.graphs = (graph("one"), graph("two"))

    def test_joint_step_updates_language_and_graph_parameters(self):
        before_lm = self.model.token_embedding.weight.detach().clone()
        before_graph = self.bridge.records.embedding.weight.detach().clone()
        metrics = joint_training_step(
            self.model, self.bridge, self.optimizer, self.tokens, self.graphs,
        )
        self.assertTrue(all(torch.isfinite(torch.tensor(v)) for v in metrics.values()))
        self.assertGreater(metrics["alignment_loss"], 0)
        self.assertFalse(torch.equal(before_lm, self.model.token_embedding.weight))
        self.assertFalse(torch.equal(before_graph, self.bridge.records.embedding.weight))

    def test_missing_bridge_parameters_in_optimizer_is_rejected(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-3)
        with self.assertRaisesRegex(ValueError, "optimizer must include"):
            joint_training_step(self.model, self.bridge, optimizer, self.tokens, self.graphs)

    def test_retrieval_metrics_are_bounded_and_restore_mode(self):
        metrics = evaluate_structure_retrieval(
            self.model, self.bridge, (self.tokens,), (self.graphs,),
        )
        self.assertGreaterEqual(metrics["recall_at_1"], 0)
        self.assertLessEqual(metrics["recall_at_1"], 1)
        self.assertGreaterEqual(metrics["recall_at_5"], metrics["recall_at_1"])
        self.assertTrue(self.model.training)
        self.assertTrue(self.bridge.training)

    def test_unpaired_batch_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "one reviewed graph"):
            joint_training_step(
                self.model, self.bridge, self.optimizer, self.tokens, (self.graphs[0],),
            )


if __name__ == "__main__":
    unittest.main()
