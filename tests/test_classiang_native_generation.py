import unittest

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_generation import generate_ordered_compositions


def graph_fixture():
    evidence = (
        EvidenceRef("e1", "source-1", "family-1", "p.1", "public-domain", True),
        EvidenceRef("e2", "source-2", "family-2", "p.2", "public-domain", True),
        EvidenceRef("e3", "source-3", "family-3", "p.3", "public-domain", False),
    )
    symbols = (
        Symbol("a", "natural", "agent", (("kind", "active"),), ("e1",)),
        Symbol("b", "natural", "object", (("kind", "passive"),), ("e2",)),
        Symbol("c", "natural", "state", (("kind", "changed"),), ("e3",)),
        Symbol("d", "natural", "isolated", (("kind", "other"),), ("e1",)),
    )
    relations = (
        Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("e1",)),
        Relation("r2", "transforms", (("source", "b"), ("target", "c")), ("e2",)),
        Relation("r3", "stabilizes", (("subject", "c"), ("object", "d")), ("e3",)),
        Relation("r4", "isolated", (("source", "a"), ("target", "d")), ("e1",)),
    )
    return SymbolGraph(evidence, symbols, relations)


class OrderedCompositionGenerationTests(unittest.TestCase):
    def test_generates_both_orders_without_sorting_semantic_sequence(self):
        result = generate_ordered_compositions(graph_fixture(), max_depth=2)
        sequences = {item.ordered_relation_ids for item in result.candidates}
        self.assertIn(("r1", "r2"), sequences)
        self.assertIn(("r2", "r1"), sequences)
        self.assertIn(("r2", "r3"), sequences)
        self.assertIn(("r3", "r2"), sequences)
        self.assertNotIn(("r1", "r3"), sequences)
        self.assertNotIn(("r3", "r1"), sequences)

    def test_generates_three_hop_paths_from_sparse_shared_symbol_transitions(self):
        result = generate_ordered_compositions(graph_fixture(), max_depth=3)
        sequences = {item.ordered_relation_ids for item in result.candidates}
        self.assertIn(("r1", "r2", "r3"), sequences)
        self.assertIn(("r3", "r2", "r1"), sequences)
        self.assertNotIn(("r1", "r3"), sequences)
        candidate = next(
            item for item in result.candidates
            if item.ordered_relation_ids == ("r1", "r2", "r3")
        )
        self.assertEqual(candidate.shared_symbol_hops[0], (("b", "patient", "source"),))
        self.assertEqual(candidate.shared_symbol_hops[1], (("c", "target", "subject"),))
        self.assertEqual(candidate.depth, 3)

    def test_evidence_lineage_includes_relation_and_symbol_evidence(self):
        result = generate_ordered_compositions(graph_fixture(), max_depth=2)
        candidate = next(
            item for item in result.candidates
            if item.ordered_relation_ids == ("r1", "r2")
        )
        self.assertEqual(candidate.evidence_ids, ("e1", "e2", "e3"))
        self.assertFalse(candidate.evidence_reviewed)

    def test_candidate_digest_binds_order_and_evidence(self):
        graph = graph_fixture()
        forward = generate_ordered_compositions(graph, max_depth=2)
        reverse = generate_ordered_compositions(graph, max_depth=2)
        first = next(x for x in forward.candidates if x.ordered_relation_ids == ("r1", "r2"))
        second = next(x for x in reverse.candidates if x.ordered_relation_ids == ("r2", "r1"))
        self.assertNotEqual(first.definition_digest, second.definition_digest)
        self.assertEqual(first.definition_digest, next(
            x.definition_digest for x in reverse.candidates
            if x.ordered_relation_ids == ("r1", "r2")
        ))

    def test_candidate_and_state_budgets_report_truncation(self):
        candidate_limited = generate_ordered_compositions(
            graph_fixture(), max_depth=2, max_candidates=1,
        )
        self.assertTrue(candidate_limited.truncated)
        self.assertEqual(candidate_limited.reason, "CANDIDATE_BUDGET_EXHAUSTED")
        self.assertEqual(len(candidate_limited.candidates), 1)

        state_limited = generate_ordered_compositions(
            graph_fixture(), max_depth=3, max_states=1,
        )
        self.assertTrue(state_limited.truncated)
        self.assertEqual(state_limited.reason, "STATE_BUDGET_EXHAUSTED")
        self.assertLessEqual(state_limited.evaluated_states, 1)

    def test_rejects_invalid_depths_and_budgets(self):
        graph = graph_fixture()
        with self.assertRaisesRegex(ValueError, "min_depth"):
            generate_ordered_compositions(graph, min_depth=1)
        with self.assertRaisesRegex(ValueError, "max_depth"):
            generate_ordered_compositions(graph, max_depth=1)
        with self.assertRaisesRegex(ValueError, "min_depth cannot exceed"):
            generate_ordered_compositions(graph, min_depth=4, max_depth=3)
        with self.assertRaisesRegex(ValueError, "max_candidates"):
            generate_ordered_compositions(graph, max_candidates=0)
        with self.assertRaisesRegex(ValueError, "max_states"):
            generate_ordered_compositions(graph, max_states=0)


if __name__ == "__main__":
    unittest.main()
