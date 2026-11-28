import unittest

from prototype.classiang_native import (
    Decision, EvidenceRef, Relation, Symbol, SymbolGraph,
    assess_relation_mapping, compose_relations, symbol_graph_from_observations,
)
from prototype.classiang_engine import (
    FeatureAtom, FeatureCandidate, Observation as ClassiangObservation,
)


def graph(*, reviewed=True):
    evidence = (
        EvidenceRef("e1", "source-1", "family-1", "p.1", "CC-BY-4.0", reviewed),
        EvidenceRef("e2", "source-2", "family-2", "p.2", "CC-BY-4.0", reviewed),
    )
    symbols = (
        Symbol("a", "mechanics", "object", (("kind", "lever"),), ("e1",)),
        Symbol("b", "mechanics", "object", (("kind", "load"),), ("e1",)),
        Symbol("c", "mechanics", "object", (("kind", "fulcrum"),), ("e2",)),
    )
    relations = (
        Relation("r1", "supports", (("agent", "a"), ("patient", "b")), ("e1",)),
        Relation("r2", "balances", (("left", "b"), ("right", "c")), ("e2",)),
    )
    return SymbolGraph(evidence, symbols, relations)


class NativeClassiangTests(unittest.TestCase):
    def test_graph_validates_evidence_and_role_references(self):
        graph().validate()
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            graph(reviewed=False).validate()

    def test_bounded_composition_preserves_lineage_and_shared_symbols(self):
        result = compose_relations(graph(), max_depth=2, max_candidates=10)
        self.assertFalse(result.truncated)
        self.assertEqual(len(result.candidates), 1)
        candidate = result.candidates[0]
        self.assertEqual(candidate.relation_ids, ("r1", "r2"))
        self.assertEqual(candidate.shared_symbols, ("b",))
        self.assertEqual(candidate.evidence_ids, ("e1", "e2"))

    def test_composition_reports_budget_exhaustion(self):
        base = graph()
        extra = Relation(
            "r3", "interacts",
            (("source", "a"), ("target", "c")), ("e1", "e2"),
        )
        dense = SymbolGraph(base.evidence, base.symbols, base.relations + (extra,))
        result = compose_relations(dense, max_depth=2, max_candidates=1)
        self.assertTrue(result.truncated)
        self.assertEqual(len(result.candidates), 1)
        self.assertEqual(result.reason, "BUDGET_EXHAUSTED")

    def test_composition_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            compose_relations(graph(), max_depth=1)
        with self.assertRaises(ValueError):
            compose_relations(graph(), max_candidates=0)

    def test_explicit_role_mapping_is_checked(self):
        source, target = graph().relations
        result = assess_relation_mapping(
            source, source,
            role_mapping=(("agent", "agent"), ("patient", "patient")),
            evidence_ids=("e1",),
        )
        self.assertEqual(result.decision, Decision.ACCEPT)
        self.assertIn("EXPLICIT_ROLE_STRUCTURE_PRESERVED_ONLY", result.reason_codes)

    def test_role_mismatch_abstains_and_missing_evidence_fails_closed(self):
        source, target = graph().relations
        result = assess_relation_mapping(
            source, target,
            role_mapping=(("agent", "left"), ("patient", "right")),
            evidence_ids=("e1", "e2"),
        )
        self.assertEqual(result.decision, Decision.ABSTAIN)
        with self.assertRaisesRegex(ValueError, "minimum 1"):
            assess_relation_mapping(
                source, source,
                role_mapping=(("agent", "agent"), ("patient", "patient")),
                evidence_ids=(),
            )
        with self.assertRaisesRegex(ValueError, "supplied relations"):
            assess_relation_mapping(
                source, source,
                role_mapping=(("agent", "agent"), ("patient", "patient")),
                evidence_ids=("fabricated-evidence",),
            )

    def test_mapping_rejects_non_injective_role_assignment(self):
        source, _ = graph().relations
        with self.assertRaisesRegex(ValueError, "injective"):
            assess_relation_mapping(
                source, source,
                role_mapping=(("agent", "same"), ("patient", "same")),
                evidence_ids=("e1",),
            )


    def test_existing_classiang_observations_adapt_to_observation_scoped_feature_nodes(self):
        observations = (
            ClassiangObservation(
                observation_id="obs-1",
                subject_id="pump-1",
                domain="mechanical",
                evidence_refs=("text-span-1",),
                features=(
                    FeatureCandidate(
                        "feature-1", FeatureAtom("function", "transfers-water"),
                        ("text-span-1",), (("diagnosis", 0.8),),
                    ),
                ),
                context=("operating-state:normal",),
            ),
            ClassiangObservation(
                observation_id="obs-2",
                subject_id="pump-1",
                domain="mechanical",
                evidence_refs=("text-span-2",),
                features=(
                    FeatureCandidate(
                        "feature-2", FeatureAtom("function", "transfers-water"),
                        ("text-span-2",), (("diagnosis", 0.7),),
                    ),
                ),
                context=("operating-state:loaded",),
            ),
        )
        evidence_catalog = {
            "text-span-1": EvidenceRef("m1-e1", "manual-1", "family-1", "p.1", "license-1", True),
            "text-span-2": EvidenceRef("m1-e2", "manual-2", "family-2", "p.2", "license-2", True),
        }
        adapted = symbol_graph_from_observations(
            observations, evidence_catalog=evidence_catalog,
        )
        adapted.validate()
        self.assertEqual(len(adapted.relations), 2)
        self.assertEqual(
            len([item for item in adapted.symbols if item.symbol_type == "subject"]), 2,
        )
        self.assertEqual({item.evidence_id for item in adapted.evidence}, {"m1-e1", "m1-e2"})
        feature_nodes = [
            item for item in adapted.symbols
            if item.symbol_type == "feature"
            and ("dimension", "function") in item.attributes
            and ("value", "transfers-water") in item.attributes
        ]
        self.assertEqual(len(feature_nodes), 2)
        self.assertEqual(len({item.symbol_id for item in feature_nodes}), 2)
        self.assertTrue(all(
            sum(1 for relation in adapted.relations if ("feature", item.symbol_id) in relation.roles) == 1
            for item in feature_nodes
        ))
        self.assertEqual(
            {relation.context[0] for relation in adapted.relations},
            {"operating-state:normal", "operating-state:loaded"},
        )

    def test_observation_adapter_preserves_unreviewed_evidence_without_gold_promotion(self):
        observation = ClassiangObservation(
            observation_id="candidate-observation",
            subject_id="candidate-subject",
            domain="classical",
            evidence_refs=("candidate-text-span",),
            features=(
                FeatureCandidate(
                    "candidate-feature", FeatureAtom("relation", "analogy-proposal"),
                    ("candidate-text-span",), (),
                ),
            ),
        )
        adapted = symbol_graph_from_observations(
            (observation,),
            evidence_catalog={
                "candidate-text-span": EvidenceRef(
                    "candidate-native-evidence", "candidate-source", "candidate-family",
                    "loc:1", "license-pending", False,
                ),
            },
        )
        adapted.validate(require_reviewed=False)
        with self.assertRaisesRegex(ValueError, "unreviewed"):
            adapted.validate()

    def test_observation_adapter_rejects_missing_or_unused_evidence_mapping(self):
        observation = ClassiangObservation(
            observation_id="obs-missing",
            subject_id="subject-missing",
            domain="mechanical",
            evidence_refs=("text-span-ref",),
            features=(
                FeatureCandidate(
                    "feature-missing", FeatureAtom("attribute", "rigid"),
                    ("text-span-ref",), (),
                ),
            ),
        )
        with self.assertRaisesRegex(ValueError, "has no native mapping"):
            symbol_graph_from_observations((observation,), evidence_catalog={})
        with self.assertRaisesRegex(ValueError, "unused by observations"):
            symbol_graph_from_observations(
                (observation,),
                evidence_catalog={
                    "text-span-ref": EvidenceRef("native-span-evidence", "doc", "family", "p.1", "license", True),
                    "unused-source-ref": EvidenceRef("unused-native-evidence", "doc", "family", "p.2", "license", True),
                },
            )


if __name__ == "__main__":
    unittest.main()
