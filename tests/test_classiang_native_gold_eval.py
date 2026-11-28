import unittest

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_gold_eval import _assert_train_test_graph_disjoint


def _graph(prefix: str, source_id: str, source_family: str) -> SymbolGraph:
    evidence_id = f"evidence:{prefix}"
    subject_id = f"subject:{prefix}"
    feature_id = f"feature:{prefix}"
    evidence = EvidenceRef(
        evidence_id=evidence_id,
        source_id=source_id,
        source_family=source_family,
        locator=f"source:{source_id}#p1",
        license_id="public_domain",
        reviewed=True,
    )
    symbols = (
        Symbol(
            symbol_id=subject_id, domain="general", symbol_type="subject",
            attributes=(), evidence_ids=(evidence_id,),
        ),
        Symbol(
            symbol_id=feature_id, domain="general", symbol_type="feature",
            attributes=(("dimension", "function"), ("value", prefix)),
            evidence_ids=(evidence_id,),
        ),
    )
    relation = Relation(
        relation_id=f"relation:{prefix}",
        relation_type="has_observed_feature",
        roles=(("subject", subject_id), ("feature", feature_id)),
        evidence_ids=(evidence_id,),
    )
    graph = SymbolGraph((evidence,), symbols, (relation,))
    graph.validate()
    return graph


class NativeGoldGraphIsolationTests(unittest.TestCase):
    def test_accepts_fully_disjoint_graph_provenance(self):
        train_dev = _graph("train", "source-train", "family-train")
        locked_test = _graph("test", "source-test", "family-test")
        _assert_train_test_graph_disjoint(train_dev, locked_test)

    def test_rejects_shared_source_id_even_when_family_id_differs(self):
        train_dev = _graph("train", "source-shared", "family-train")
        locked_test = _graph("test", "source-shared", "family-test")
        with self.assertRaisesRegex(ValueError, "source_ids"):
            _assert_train_test_graph_disjoint(train_dev, locked_test)

    def test_rejects_shared_source_family(self):
        train_dev = _graph("train", "source-train", "family-shared")
        locked_test = _graph("test", "source-test", "family-shared")
        with self.assertRaisesRegex(ValueError, "source_families"):
            _assert_train_test_graph_disjoint(train_dev, locked_test)

    def test_rejects_shared_evidence_id(self):
        train_dev = _graph("train", "source-train", "family-train")
        test = _graph("test", "source-test", "family-test")
        altered_test = SymbolGraph(
            evidence=(EvidenceRef(
                "evidence:train", "source-test", "family-test",
                "source:source-test#p1", "public_domain", True,
            ),),
            symbols=tuple(Symbol(
                symbol_id=row.symbol_id, domain=row.domain,
                symbol_type=row.symbol_type, attributes=row.attributes,
                evidence_ids=("evidence:train",), context=row.context,
                version=row.version,
            ) for row in test.symbols),
            relations=tuple(Relation(
                relation_id=row.relation_id, relation_type=row.relation_type,
                roles=row.roles, evidence_ids=("evidence:train",),
                conditions=row.conditions, context=row.context, version=row.version,
            ) for row in test.relations),
        )
        altered_test.validate()
        with self.assertRaisesRegex(ValueError, "evidence_ids"):
            _assert_train_test_graph_disjoint(train_dev, altered_test)


if __name__ == "__main__":
    unittest.main()
