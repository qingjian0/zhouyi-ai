import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_admission import NativeGoldAdmissionReceipt
from prototype.classiang_native_learning import CompositionLabel
from prototype.classiang_native_foundation import task_annotation_provenance_sha256
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample, NativeCompositionQuery, NativeRelationalCompositionModel,
    OrderAdjudication, _load_reviewed_task_annotations, _summarize_test_predictions,
    _tokens, project_graph_for_examples, train_verified_native_model,
)


def fixture():
    evidence = (
        EvidenceRef("e1", "src", "family", "p.1", "CC-BY-4.0", True),
        EvidenceRef("e2", "src", "family", "p.2", "CC-BY-4.0", True),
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


def example(graph, example_id, order, label, split="train"):
    label_row = CompositionLabel(
        example_id=example_id, group_id="case", source_family="family",
        relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
        label=label, reviewed=True, label_basis="ai_reviewed_pair",
        reviewer_id="reviewer-a", adjudication_id="adjudicator",
        reviewer_ids=("reviewer-a", "reviewer-b"),
        ai_review_provenance_sha256="c" * 64,
        scope="explicit-mechanism-order",
        conditions=("unconditional",), annotation_schema_version=2,
        composition_order=order, composition_order_evidence_ids=("e1", "e2"),
    )
    receipt = NativeGoldAdmissionReceipt(
        example_id=example_id, case_id="case", split=split,
        source_lineage=("work", "edition", "witness"),
        native_evidence_ids=("e1", "e2"), m1_reference_count=2,
        verified_span_count=2, m2_record_sha256="a" * 64,
        m2_verification_sha256="b" * 64,
        ai_review_provenance_sha256="c" * 64,
    )
    order_row = OrderAdjudication(
        relation_ids=order, evidence_ids=("e1", "e2"),
        reviewer_id="reviewer-a", adjudicator_id="adjudicator",
        scope="explicit-mechanism-order",
    )
    return AdmittedCompositionExample(label_row, receipt, order_row, ("season:spring",))


class NativeRelationalCompositionTests(unittest.TestCase):
    def test_trains_on_admitted_ordered_examples_and_round_trips(self):
        graph = fixture()
        rows = (
            example(graph, "forward-positive", ("r1", "r2"), 1),
            example(graph, "reverse-negative", ("r2", "r1"), 0),
        )
        model = NativeRelationalCompositionModel.initialize(
            graph, dimension=8, seed=9, context_values=("season:spring",),
        )
        losses = model.fit(graph, rows, epochs=8, learning_rate=0.02, seed=9)
        self.assertLess(losses[-1], losses[0])
        prediction = model.predict(graph, rows[0])
        self.assertEqual(prediction["ordered_relation_ids"], ["r1", "r2"])
        self.assertEqual(set(prediction["probabilities"]), {"0", "1", "2"})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "native-operator.json"
            digest = model.save(path)
            restored = NativeRelationalCompositionModel.load(path)
            self.assertEqual(len(digest), 64)
            self.assertEqual(restored.to_dict(), model.to_dict())

    def test_rejects_order_without_admitted_evidence(self):
        graph = fixture()
        row = example(graph, "missing-order-evidence", ("r1", "r2"), 1)
        bad_order = OrderAdjudication(
            relation_ids=("r1", "r2"), evidence_ids=("fabricated",),
            reviewer_id="reviewer", adjudicator_id="adjudicator",
            scope="explicit-mechanism-order",
        )
        bad = AdmittedCompositionExample(row.label, row.receipt, bad_order, row.context)
        with self.assertRaisesRegex(ValueError, "not covered"):
            bad.validate(graph)

    def test_calibrates_only_on_m2_validation_split(self):
        graph = fixture()
        train_rows = (
            example(graph, "train-positive", ("r1", "r2"), 1),
            example(graph, "train-negative", ("r2", "r1"), 0),
        )
        validation = example(graph, "validation-positive", ("r1", "r2"), 1, split="validation")
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=4)
        model.fit(graph, train_rows, epochs=2, learning_rate=0.02)
        threshold = model.calibrate(graph, (validation,))
        self.assertGreaterEqual(threshold, 0.0)
        self.assertLessEqual(threshold, 1.0)



    def test_foundation_gold_backend_fails_closed_without_three_task_partitions(self):
        with self.assertRaisesRegex(ValueError, "task label spaces"):
            train_verified_native_model(
                graph_path="unused-train-graph.json",
                test_graph_path="unused-test-graph.json",
                train_labels_path="unused-train-labels.jsonl",
                validation_labels_path="unused-validation-labels.jsonl",
                test_labels_path="unused-test-labels.jsonl",
                train_admission_path="unused-train-admission.jsonl",
                validation_admission_path="unused-validation-admission.jsonl",
                test_admission_path="unused-test-admission.jsonl",
                m1_database="unused-m1.sqlite",
                checkpoint_path="unused-checkpoint.json",
                report_path="unused-report.json",
                model_backend="foundation",
            )

    def test_native_operator_requires_source_rights_before_m1_preflight(self):
        arguments = dict(
            graph_path="unused-graph.json",
            test_graph_path="unused-test-graph.json",
            train_labels_path="unused-train-labels.jsonl",
            validation_labels_path="unused-validation-labels.jsonl",
            test_labels_path="unused-test-labels.jsonl",
            train_admission_path="unused-train-admission.jsonl",
            validation_admission_path="unused-validation-admission.jsonl",
            test_admission_path="unused-test-admission.jsonl",
            m1_database="unused-m1.sqlite",
            checkpoint_path="unused-checkpoint.json",
            report_path="unused-report.json",
        )
        with patch(
            "prototype.classiang_native_operator_model._run_native_gold_preflight",
            side_effect=AssertionError("M1/M2 preflight must not run"),
        ):
            with self.assertRaisesRegex(ValueError, "source-specific.*rights receipt"):
                train_verified_native_model(**arguments)

    def test_native_operator_runs_isolated_rights_gate_before_m1_preflight(self):
        events = []

        def rights_gate(**kwargs):
            events.append(("rights_preflight", kwargs.get("required_use")))
            return {
                "rights_file_sha256": {
                    "train": "a" * 64,
                    "validation": "b" * 64,
                    "test": "c" * 64,
                }
            }

        def stop_before_m1(**kwargs):
            events.append(("m1_gold_preflight", kwargs.get("required_use")))
            raise RuntimeError("stopped after rights preflight")

        arguments = dict(
            graph_path="unused-graph.json",
            test_graph_path="unused-test-graph.json",
            train_labels_path="unused-train-labels.jsonl",
            validation_labels_path="unused-validation-labels.jsonl",
            test_labels_path="unused-test-labels.jsonl",
            train_admission_path="unused-train-admission.jsonl",
            validation_admission_path="unused-validation-admission.jsonl",
            test_admission_path="unused-test-admission.jsonl",
            train_rights_receipts_path="unused-train-rights.jsonl",
            validation_rights_receipts_path="unused-validation-rights.jsonl",
            test_rights_receipts_path="unused-test-rights.jsonl",
            m1_database="unused-m1.sqlite",
            checkpoint_path="unused-checkpoint.json",
            report_path="unused-report.json",
        )
        with patch(
            "prototype.classiang_native_operator_model.run_training_rights_preflight",
            side_effect=rights_gate,
        ), patch(
            "prototype.classiang_native_operator_model._run_native_gold_preflight",
            side_effect=stop_before_m1,
        ):
            with self.assertRaisesRegex(RuntimeError, "stopped after rights preflight"):
                train_verified_native_model(**arguments)
        self.assertEqual(
            events,
            [
                ("rights_preflight", "native_structural_model_training"),
                ("m1_gold_preflight", "native_structural_model_training"),
            ],
        )


    def test_reviewed_task_annotation_loader_preserves_task_and_example_identity(self):
        payload = {
            "example_id": "train-positive",
            "task": "aspect_selection",
            "label": "function",
            "source_family": "family",
            "group_id": "case",
            "evidence_ids": ["e1", "e2"],
            "reviewer_id": "task-reviewer",
            "adjudication_id": "task-adjudicator",
            "reviewer_ids": ["task-reviewer", "task-reviewer-2"],
            "reviewer_invocation_ids": ["task-invoke-1", "task-invoke-2"],
            "adjudication_invocation_id": "task-adjudication-invoke",
            "model_provider": "test-provider",
            "reviewer_model_ids": ["model-a", "model-b"],
            "reviewer_model_versions": ["v1", "v1"],
            "adjudicator_model_id": "model-c",
            "adjudicator_model_version": "v1",
            "ai_review_provenance_sha256": "",
            "label_basis": "ai_reviewed_task",
            "reviewer_ids": ["task-reviewer", "task-reviewer-2"],
            "reviewer_invocation_ids": ["task-invoke-1", "task-invoke-2"],
            "adjudication_invocation_id": "task-adjudication-invoke",
            "model_provider": "test-provider",
            "reviewer_model_ids": ["model-a", "model-b"],
            "reviewer_model_versions": ["v1", "v1"],
            "adjudicator_model_id": "model-c",
            "adjudicator_model_version": "v1",
            "ai_review_provenance_sha256": "a" * 64,
            "scope": "independent-task-review",
            "label_basis": "ai_reviewed_task",
            "reviewed": True,
        }
        payload["ai_review_provenance_sha256"] = task_annotation_provenance_sha256(payload)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task-annotations.jsonl"
            path.write_text(json.dumps(payload) + "\n", encoding="utf-8")
            loaded = _load_reviewed_task_annotations(path)
        annotation = loaded["aspect_selection"]["train-positive"]
        self.assertEqual(annotation.label, "function")
        self.assertEqual(annotation.evidence_ids, ("e1", "e2"))
        self.assertEqual(annotation.adjudication_id, "task-adjudicator")

    def test_reviewed_task_annotation_loader_rejects_duplicate_task_example(self):
        payload = {
            "example_id": "train-positive",
            "task": "aspect_selection",
            "label": "function",
            "source_family": "family",
            "group_id": "case",
            "evidence_ids": ["e1"],
            "reviewer_id": "task-reviewer",
            "adjudication_id": "task-adjudicator",
            "reviewer_ids": ["task-reviewer", "task-reviewer-2"],
            "reviewer_invocation_ids": ["task-invoke-1", "task-invoke-2"],
            "adjudication_invocation_id": "task-adjudication-invoke",
            "model_provider": "test-provider",
            "reviewer_model_ids": ["model-a", "model-b"],
            "reviewer_model_versions": ["v1", "v1"],
            "adjudicator_model_id": "model-c",
            "adjudicator_model_version": "v1",
            "ai_review_provenance_sha256": "",
            "label_basis": "ai_reviewed_task",
            "reviewer_ids": ["task-reviewer", "task-reviewer-2"],
            "reviewer_invocation_ids": ["task-invoke-1", "task-invoke-2"],
            "adjudication_invocation_id": "task-adjudication-invoke",
            "model_provider": "test-provider",
            "reviewer_model_ids": ["model-a", "model-b"],
            "reviewer_model_versions": ["v1", "v1"],
            "adjudicator_model_id": "model-c",
            "adjudicator_model_version": "v1",
            "ai_review_provenance_sha256": "a" * 64,
            "scope": "independent-task-review",
            "label_basis": "ai_reviewed_task",
            "reviewed": True,
        }
        payload["ai_review_provenance_sha256"] = task_annotation_provenance_sha256(payload)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "task-annotations.jsonl"
            path.write_text(
                json.dumps(payload) + "\n" + json.dumps(payload) + "\n",
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "duplicate reviewed task annotation"):
                _load_reviewed_task_annotations(path)

    def test_training_projection_excludes_validation_only_graph_assets(self):
        graph = fixture()
        extra_evidence = EvidenceRef("e3", "src-validation", "family-validation", "p.3", "CC-BY-4.0", True)
        extra_symbol = Symbol("validation-only", "classical", "novel", (("kind", "unseen"),), ("e3",))
        extra_relation = Relation("r3", "validation-only-relation",
                                  (("source", "validation-only"), ("target", "a")), ("e3",))
        full_graph = SymbolGraph(
            graph.evidence + (extra_evidence,), graph.symbols + (extra_symbol,),
            graph.relations + (extra_relation,),
        )
        training_example = example(full_graph, "train-projection", ("r1", "r2"), 1)
        projected = project_graph_for_examples(full_graph, (training_example,))
        self.assertEqual({item.relation_id for item in projected.relations}, {"r1", "r2"})
        self.assertNotIn("r3", {item.relation_id for item in projected.relations})
        self.assertNotIn("e3", {item.evidence_id for item in projected.evidence})
        self.assertEqual({item.symbol_id for item in projected.symbols}, {"a", "b"})


    def test_role_bound_attribute_features_distinguish_argument_reversal(self):
        graph = fixture()
        swapped = Relation(
            "r-swapped", "initiates",
            (("agent", "b"), ("patient", "a")), ("e1", "e2"),
        )
        swapped_graph = SymbolGraph(
            graph.evidence, graph.symbols, graph.relations + (swapped,),
        )
        tokens = _tokens(swapped_graph)
        self.assertNotEqual(tokens["r1"], tokens["r-swapped"])
        self.assertIn("role-attribute:agent|kind=active", tokens["r1"])
        self.assertIn("role-attribute:agent|kind=passive", tokens["r-swapped"])

    def test_prediction_trace_exposes_role_bindings_and_adjacent_composition_links(self):
        graph = fixture()
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=6)
        result = model.predict_query(
            graph, NativeCompositionQuery(("r1", "r2")),
        )
        self.assertEqual(len(result["operator_trace"]), 2)
        self.assertEqual(result["operator_trace"][0]["role_bindings"][0]["role"], "agent")
        self.assertTrue(result["structural_path_complete"])
        self.assertEqual(
            {item["symbol_id"] for item in result["composition_links"]}, {"a", "b"},
        )
        self.assertTrue(all(item["from_relation_id"] == "r1" for item in result["composition_links"]))
        self.assertTrue(all(item["to_relation_id"] == "r2" for item in result["composition_links"]))


    def test_shared_symbol_link_changes_the_forward_state(self):
        graph = fixture()
        # Keep both relation descriptors identical but replace r2's shared
        # symbols. A relation-only sequence encoder cannot distinguish these.
        disconnected_symbols = graph.symbols + (
            Symbol("b2", "classical", "object", (("kind", "passive"),), ("e2",)),
            Symbol("a2", "classical", "agent", (("kind", "active"),), ("e1",)),
        )
        disconnected_relations = (
            graph.relations[0],
            Relation("r2", "constrains", (("source", "b2"), ("target", "a2")), ("e2",)),
        )
        disconnected_graph = SymbolGraph(
            graph.evidence, disconnected_symbols, disconnected_relations,
        )
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=21)
        model.embeddings = {token: [0.0] * model.dimension for token in model.vocabulary}
        model.embeddings["composition-link:connected"][0] = 1.0
        model.embeddings["composition-link:disconnected"][0] = -1.0
        model.recurrent = [[0.0] * model.dimension for _ in range(model.dimension)]
        model.relation_projection = [[0.0] * model.dimension for _ in range(model.dimension)]
        model.context_projection = [[0.0] * model.dimension for _ in range(model.dimension)]
        model.link_projection = [
            [1.0 if row == col else 0.0 for col in range(model.dimension)]
            for row in range(model.dimension)
        ]
        model.recurrent_bias = [0.0] * model.dimension
        connected_state = model._forward_sequence(graph, ("r1", "r2"), ())[1][-1][1]
        disconnected_state = model._forward_sequence(
            disconnected_graph, ("r1", "r2"), (),
        )[1][-1][1]
        self.assertNotEqual(connected_state, disconnected_state)
        self.assertGreater(connected_state[0], 0.0)
        self.assertLess(disconnected_state[0], 0.0)

    def test_context_intervention_changes_composition_state(self):
        graph = fixture()
        model = NativeRelationalCompositionModel.initialize(
            graph, dimension=8, seed=31,
            context_values=("season:spring", "season:winter"),
        )
        model.embeddings = {token: [0.0] * model.dimension for token in model.vocabulary}
        model.embeddings["composition-context:season:spring"][0] = 1.0
        model.embeddings["composition-context:season:winter"][0] = -1.0
        model.recurrent = [[0.0] * model.dimension for _ in range(model.dimension)]
        model.relation_projection = [[0.0] * model.dimension for _ in range(model.dimension)]
        model.link_projection = [[0.0] * model.dimension for _ in range(model.dimension)]
        model.context_projection = [
            [1.0 if row == col else 0.0 for col in range(model.dimension)]
            for row in range(model.dimension)
        ]
        spring = model._forward_sequence(
            graph, ("r1", "r2"), ("season:spring",),
        )[1][-1][1]
        winter = model._forward_sequence(
            graph, ("r1", "r2"), ("season:winter",),
        )[1][-1][1]
        self.assertNotEqual(spring, winter)
        self.assertGreater(spring[0], 0.0)
        self.assertLess(winter[0], 0.0)

    def test_relation_order_permutation_changes_composed_state(self):
        graph = fixture()
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=37)
        forward = model._forward_sequence(graph, ("r1", "r2"), ())[1][-1][1]
        reverse = model._forward_sequence(graph, ("r2", "r1"), ())[1][-1][1]
        self.assertNotEqual(forward, reverse)

    def test_three_hop_path_coherence_detects_disconnected_transition(self):
        graph = fixture()
        connected_r3 = Relation(
            "r3", "transforms", (("input", "a"), ("output", "b")), ("e1", "e2"),
        )
        connected_graph = SymbolGraph(
            graph.evidence, graph.symbols, graph.relations + (connected_r3,),
        )
        model = NativeRelationalCompositionModel.initialize(
            connected_graph, dimension=8, seed=41,
        )
        connected = model.predict_query(
            connected_graph, NativeCompositionQuery(("r1", "r2", "r3")),
        )
        self.assertTrue(connected["structural_path_complete"])
        self.assertEqual(len(connected["operator_trace"]), 3)
        self.assertEqual(
            [(item["from_relation_id"], item["to_relation_id"])
             for item in connected["composition_links"]
             if item["from_relation_id"] != "r1"],
            [("r2", "r3"), ("r2", "r3")],
        )

        disconnected_symbols = graph.symbols + (
            Symbol("c", "classical", "agent", (("kind", "active"),), ("e1",)),
            Symbol("d", "classical", "object", (("kind", "passive"),), ("e2",)),
        )
        disconnected_r3 = Relation(
            "r3", "transforms", (("input", "c"), ("output", "d")), ("e1", "e2"),
        )
        disconnected_graph = SymbolGraph(
            graph.evidence, disconnected_symbols, graph.relations + (disconnected_r3,),
        )
        disconnected = model.predict_query(
            disconnected_graph, NativeCompositionQuery(("r1", "r2", "r3")),
        )
        self.assertFalse(disconnected["structural_path_complete"])
        self.assertFalse(any(
            item["from_relation_id"] == "r2" and item["to_relation_id"] == "r3"
            for item in disconnected["composition_links"]
        ))

    def test_unreviewed_candidate_graph_can_be_scored_without_gold_promotion(self):
        graph = fixture()
        evidence = graph.evidence + (
            EvidenceRef("e3", "candidate-source", "candidate-family", "p.3", "CC-BY-4.0", False),
        )
        symbols = graph.symbols + (
            Symbol("novel", "candidate-domain", "candidate-type",
                   (("unseen-key", "unseen-value"),), ("e3",)),
            Symbol("anchor", "classical", "agent", (("kind", "active"),), ("e1",)),
        )
        relations = graph.relations + (
            Relation("r3", "candidate-relation",
                     (("novel-role", "novel"), ("anchor-role", "anchor")), ("e3",)),
        )
        candidate_graph = SymbolGraph(evidence, symbols, relations)
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=4)
        model.minimum_coverage = 1.0
        result = model.predict_query(
            candidate_graph, NativeCompositionQuery(("r1", "r3")),
        )
        self.assertEqual(result["gold_status"], "not_gold")
        self.assertFalse(result["evidence_reviewed"])
        self.assertIn("e3", result["unreviewed_evidence_ids"])
        self.assertEqual(result["abstention_reason"], "LOW_TYPED_VOCABULARY_COVERAGE")
        self.assertIsNone(result["decision"])
        self.assertEqual(result["decision_status"], "abstained")

    def test_predict_query_does_not_require_gold_label_or_admission(self):
        graph = fixture()
        model = NativeRelationalCompositionModel.initialize(
            graph, dimension=8, seed=3, context_values=("season:spring",),
        )
        query = NativeCompositionQuery(("r1", "r2"), ("season:spring",))
        result = model.predict_query(graph, query)
        self.assertEqual(result["gold_status"], "not_gold")
        self.assertEqual(result["ordered_relation_ids"], ["r1", "r2"])
        self.assertEqual(result["order_basis"], "explicit_inference_hypothesis")
        self.assertEqual(set(result["evidence_ids"]), {"e1", "e2"})
        self.assertNotIn("admission_verification_sha256", result)

    def test_counterexample_revision_targets_one_hop_and_persists_provenance(self):
        graph = fixture()
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=12)
        query = NativeCompositionQuery(("r1", "r2"))
        current = model.predict_query(graph, query)["predicted_class"]
        target = 1 if current == 0 else 0
        row = example(graph, "counterexample", ("r1", "r2"), target)
        before_projection = [values[:] for values in model.relation_projection]
        before_link_projection = [values[:] for values in model.link_projection]
        output_head_before = [values[:] for values in model.output_weights]
        revision = model.revise_from_counterexample(
            graph, row, responsible_relation_id="r2", epochs=3, learning_rate=0.02,
        )
        self.assertEqual(revision.responsible_relation_id, "r2")
        self.assertEqual(revision.hop_index, 1)
        self.assertEqual(revision.target_label, target)
        self.assertEqual(revision.evidence_ids, ("e1", "e2"))
        self.assertEqual(revision.source_lineage, ("work", "edition", "witness"))
        self.assertEqual(len(model.revision_history), 1)
        self.assertNotEqual(before_projection, model.relation_projection)
        self.assertNotEqual(before_link_projection, model.link_projection)
        self.assertEqual(output_head_before, model.output_weights)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "revised.json"
            model.save(path)
            restored = NativeRelationalCompositionModel.load(path)
            self.assertEqual(restored.revision_history, model.revision_history)

    def test_checkpoint_loader_rejects_malformed_shapes_and_duplicate_vocabulary(self):
        graph = fixture()
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=43)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "checkpoint.json"
            model.save(path)
            original = json.loads(path.read_text(encoding="utf-8"))

            malformed_bias = dict(original)
            malformed_bias["output_bias"] = [0.0, 0.0]
            path.write_text(json.dumps(malformed_bias), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "output_bias"):
                NativeRelationalCompositionModel.load(path)

            duplicate_vocab = dict(original)
            duplicate_vocab["vocabulary"] = list(original["vocabulary"]) + [original["vocabulary"][0]]
            path.write_text(json.dumps(duplicate_vocab), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vocabulary"):
                NativeRelationalCompositionModel.load(path)

            invalid_threshold = dict(original)
            invalid_threshold["minimum_coverage"] = 1.5
            path.write_text(json.dumps(invalid_threshold), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "threshold"):
                NativeRelationalCompositionModel.load(path)

    def test_fit_rejects_non_train_receipts(self):
        graph = fixture()
        row = example(graph, "validation-row", ("r1", "r2"), 1, split="test")
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8)
        with self.assertRaisesRegex(ValueError, "train-split"):
            model.fit(graph, (row,), epochs=1)


    def test_adjudicated_unknown_class_is_distinct_from_abstention(self):
        graph = fixture()
        model = NativeRelationalCompositionModel.initialize(graph, dimension=8, seed=53)
        model.output_weights = [[0.0] * model.dimension for _ in range(3)]
        model.output_bias = [0.0, 0.0, 12.0]
        model.confidence_threshold = 0.5
        model.minimum_coverage = 0.0
        result = model.predict_query(graph, NativeCompositionQuery(("r1", "r2")))
        self.assertEqual(result["predicted_class"], 2)
        self.assertEqual(result["decision"], 2)
        self.assertEqual(result["decision_status"], "classified")
        self.assertIsNone(result["abstention_reason"])

    def test_test_metrics_do_not_count_abstention_as_unknown_class(self):
        graph = fixture()
        rows = (
            example(graph, "val-positive-abstained", ("r1", "r2"), 1, split="test"),
            example(graph, "val-unknown-classified", ("r1", "r2"), 2, split="test"),
            example(graph, "val-negative-classified", ("r1", "r2"), 0, split="test"),
        )
        predictions = (
            {
                "predicted_class": 1, "decision": None,
                "decision_status": "abstained", "abstention_reason": "LOW_PREDICTIVE_CONFIDENCE",
            },
            {
                "predicted_class": 2, "decision": 2,
                "decision_status": "classified", "abstention_reason": None,
            },
            {
                "predicted_class": 1, "decision": 1,
                "decision_status": "classified", "abstention_reason": None,
            },
        )
        metrics = _summarize_test_predictions(rows, predictions)
        self.assertEqual(metrics["test_confusion_matrix"]["1"]["1"], 1)
        self.assertEqual(metrics["test_confusion_matrix"]["2"]["2"], 1)
        self.assertEqual(metrics["test_selective_confusion_matrix"]["1"]["1"], 0)
        self.assertEqual(metrics["test_abstention_count"], 1)
        self.assertEqual(metrics["test_abstention_by_gold_class"]["1"], 1)
        self.assertAlmostEqual(metrics["test_decision_coverage"], 2 / 3)
        self.assertEqual(metrics["test_selective_accuracy"], 0.5)

    def test_test_metrics_reject_ambiguous_abstention_metadata(self):
        graph = fixture()
        row = example(graph, "val-ambiguous", ("r1", "r2"), 1, split="test")
        ambiguous = {
            "predicted_class": 1, "decision": 2,
            "decision_status": "abstained", "abstention_reason": "LOW_PREDICTIVE_CONFIDENCE",
        }
        with self.assertRaisesRegex(ValueError, "must not emit a class decision"):
            _summarize_test_predictions((row,), (ambiguous,))


if __name__ == "__main__":
    unittest.main()
