import tempfile
import unittest
from pathlib import Path

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_gold_eval import (
    _assert_train_test_graph_disjoint, _load_native_model_checkpoint,
)
from prototype.classiang_native_parallel import ParallelSparseHyperedgeModel
from prototype.classiang_native_foundation import (
    MODEL_TYPE as FOUNDATION_MODEL_TYPE, NativeClassiangFoundationModel,
)
from prototype.classiang_native_graph_artifact import build_graph_artifact_metadata, validate_graph_artifact_payload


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
    def test_locked_evaluator_dispatches_parallel_checkpoint_by_model_type(self):
        graph = _graph("parallel", "source-parallel", "family-parallel")
        model = ParallelSparseHyperedgeModel.initialize(graph, dimension=4, seed=5)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "parallel.json"
            model.save(checkpoint)
            loaded = _load_native_model_checkpoint(checkpoint)
        self.assertIsInstance(loaded, ParallelSparseHyperedgeModel)
        self.assertEqual(loaded.to_dict(), model.to_dict())

    def test_locked_evaluator_dispatches_foundation_checkpoint_by_model_type(self):
        graph = _graph("foundation", "source-foundation", "family-foundation")
        model = NativeClassiangFoundationModel.initialize(
            graph,
            task_label_spaces={"aspect_selection": ("function", "shape")},
            dimension=4,
            max_order=4,
            seed=7,
        )
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "foundation.json"
            model.save(checkpoint)
            loaded = _load_native_model_checkpoint(checkpoint)
        self.assertIsInstance(loaded, NativeClassiangFoundationModel)
        self.assertEqual(loaded.to_dict(), model.to_dict())
        self.assertEqual(loaded.to_dict()["model_type"], FOUNDATION_MODEL_TYPE)

    def test_graph_artifact_metadata_binds_role_graph_only_and_manifest(self):
        manifest = "a" * 64
        train_metadata = build_graph_artifact_metadata(
            role="train", graph_only=False, manifest_sha256=manifest,
            source_dataset_sha256={"train": "b" * 64},
        )
        payload = {
            "schema_version": 1,
            "artifact_metadata": train_metadata,
            "evidence": [], "symbols": [], "relations": [],
        }
        accepted = validate_graph_artifact_payload(
            payload, expected_role="train", expected_graph_only=False,
            expected_manifest_sha256=manifest,
        )
        self.assertEqual(accepted["role"], "train")
        with self.assertRaisesRegex(ValueError, "role must be locked_test"):
            validate_graph_artifact_payload(
                payload, expected_role="locked_test", expected_graph_only=True,
            )
        with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
            validate_graph_artifact_payload(
                payload, expected_role="train", expected_graph_only=False,
                expected_manifest_sha256="c" * 64,
            )

    def test_graph_metadata_rejects_locked_test_marked_train_validation(self):
        payload = {
            "schema_version": 1,
            "artifact_metadata": build_graph_artifact_metadata(
                role="locked_test", graph_only=True, manifest_sha256="a" * 64,
                source_dataset_sha256={"locked_test": "b" * 64},
            ),
            "evidence": [], "symbols": [], "relations": [],
        }
        with self.assertRaisesRegex(ValueError, "role must be train_validation"):
            validate_graph_artifact_payload(
                payload, expected_role="train_validation", expected_graph_only=False,
            )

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
