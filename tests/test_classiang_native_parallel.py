import json
import math
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_admission import NativeGoldAdmissionReceipt
from prototype.classiang_native_learning import CompositionLabel
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample, NativeCompositionQuery, OrderAdjudication,
    _summarize_test_predictions,
)
from prototype.classiang_native_parallel import (
    MODEL_TYPE, ParallelSparseHyperedgeModel, WeakCompositionExample,
)
from prototype.classiang_native_intervention_eval import (
    ContextInterventionPair, evaluate_context_interventions,
)


def graph_fixture(disconnected=False):
    evidence = (
        EvidenceRef("e1", "src1", "family1", "p.1", "CC-BY-4.0", True),
        EvidenceRef("e2", "src2", "family1", "p.2", "CC-BY-4.0", True),
        EvidenceRef("e3", "src3", "family1", "p.3", "CC-BY-4.0", True),
    )
    symbols = (
        Symbol("a", "natural", "agent", (("kind", "active"),), ("e1",)),
        Symbol("b", "natural", "object", (("kind", "passive"),), ("e1",)),
        Symbol("c", "natural", "agent", (("kind", "active"),), ("e2",)),
        Symbol("d", "natural", "state", (("kind", "changed"),), ("e2",)),
        Symbol("e", "natural", "process", (("kind", "ongoing"),), ("e3",)),
        Symbol("f", "natural", "state", (("kind", "stable"),), ("e3",)),
    )
    if disconnected:
        relations = (
            Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("e1",)),
            Relation("r2", "transforms", (("agent", "c"), ("result", "d")), ("e2",)),
            Relation("r3", "stabilizes", (("process", "e"), ("result", "f")), ("e3",)),
        )
    else:
        relations = (
            Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("e1",)),
            Relation("r2", "transforms", (("source", "b"), ("target", "c")), ("e2",)),
            Relation("r3", "stabilizes", (("subject", "c"), ("object", "d")), ("e3",)),
        )
    return SymbolGraph(evidence, symbols, relations)



def admitted_train_example(example_id, label_value):
    label = CompositionLabel(
        example_id=example_id, group_id=f"group-{example_id}",
        source_family="family1", relation_ids=("r1", "r2"),
        evidence_ids=("e1", "e2"), label=label_value, reviewed=True,
        label_basis="ai_reviewed_pair", reviewer_id=f"reviewer-{example_id}", reviewer_ids=(f"reviewer-{example_id}", "ai-reviewer-peer"), ai_review_provenance_sha256="c" * 64,
        adjudication_id=f"adjudicator-{example_id}", scope="gradient-check",
        conditions=("unconditional",), annotation_schema_version=2,
        composition_order=("r1", "r2"),
        composition_order_evidence_ids=("e1", "e2"),
    )
    receipt = NativeGoldAdmissionReceipt(
        example_id=example_id, case_id=f"group-{example_id}", split="train",
        source_lineage=(f"work-{example_id}", "edition-1", "witness-1"),
        native_evidence_ids=("e1", "e2"), m1_reference_count=2,
        verified_span_count=2, m2_record_sha256="a" * 64,
        m2_verification_sha256="b" * 64,
        ai_review_provenance_sha256="c" * 64,
    )
    order = OrderAdjudication(
        relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
        reviewer_id=f"reviewer-{example_id}",
        adjudicator_id=f"adjudicator-{example_id}", scope="gradient-check",
    )
    return AdmittedCompositionExample(label, receipt, order, ())



def weak_graph_fixture(reviewed=False, license_id="CC0-1.0"):
    evidence = (
        EvidenceRef("we1", "weak-src", "weak-family", "book:p1", license_id, reviewed),
        EvidenceRef("we2", "weak-src", "weak-family", "book:p1", license_id, reviewed),
        EvidenceRef("we3", "weak-src", "weak-family", "book:p1", license_id, reviewed),
    )
    symbols = (
        Symbol("wa", "natural", "agent", (("kind", "active"),), ("we1",)),
        Symbol("wb", "natural", "object", (("kind", "passive"),), ("we1",)),
        Symbol("wc", "natural", "agent", (("kind", "active"),), ("we2",)),
        Symbol("wd", "natural", "state", (("kind", "changed"),), ("we2",)),
        Symbol("we", "natural", "process", (("kind", "ongoing"),), ("we3",)),
        Symbol("wf", "natural", "state", (("kind", "stable"),), ("we3",)),
    )
    relations = (
        Relation("wr1", "initiates", (("agent", "wa"), ("patient", "wb")), ("we1",)),
        Relation("wr2", "transforms", (("source", "wb"), ("target", "wc")), ("we2",)),
        Relation("wr3", "stabilizes", (("subject", "we"), ("object", "wf")), ("we3",)),
    )
    return SymbolGraph(evidence, symbols, relations)


def weak_example(example_id, label, *, confidence=0.8, status="weak", license_id="CC0-1.0", manifest_sha256="d" * 64):
    return WeakCompositionExample(
        example_id=example_id, relation_ids=("wr1", "wr2"),
        evidence_ids=("we1", "we2"), context=(), label=label,
        confidence=confidence, annotation_status=status,
        source_id="weak-src", source_locator="book:p1",
        source_family_id="weak-family", group_id=f"group-{example_id}",
        generator_version="weak-rules-v1", source_repository="fixture://weak-corpus",
        source_revision="fixture-rev", corpus_manifest_sha256=manifest_sha256,
        license_id=license_id, training_permitted=True,
        attribution_required=license_id != "CC0-1.0",
        share_alike_required=license_id == "CC-BY-SA-4.0",
    )


class ParallelSparseHyperedgeTests(unittest.TestCase):

    def test_weak_fit_updates_native_hyperedge_parameters_without_gold_admission(self):
        graph = weak_graph_fixture()
        examples = (weak_example("weak-positive", 1), weak_example("weak-negative", 0, confidence=0.6))
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=41, require_reviewed=False,
        )
        before = {
            "embedding": model.embeddings["relation:initiates"][0],
            "factor": model.factors[0][0],
            "position": model.position_bias[0][0],
            "output": model.output_weights[0][0],
        }
        losses = model.fit_weak(graph, examples, epochs=2, learning_rate=0.01, seed=43)
        self.assertEqual(len(losses), 2)
        self.assertTrue(all(math.isfinite(value) for value in losses))
        self.assertEqual(model.weak_trained_examples, 2)
        self.assertEqual(model.trained_examples, 0)
        self.assertEqual(model.epochs, 2)
        self.assertNotEqual(model.embeddings["relation:initiates"][0], before["embedding"])
        self.assertNotEqual(model.factors[0][0], before["factor"])
        self.assertNotEqual(model.position_bias[0][0], before["position"])
        self.assertNotEqual(model.output_weights[0][0], before["output"])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "weak-native.json"
            model.save(path)
            restored = ParallelSparseHyperedgeModel.load(path)
            self.assertEqual(restored.weak_trained_examples, 2)
            self.assertEqual(restored.weak_training_provenance, model.weak_training_provenance)
            self.assertEqual(restored.weak_training_provenance[0]["license_id"], "CC0-1.0")
            self.assertEqual(restored.weak_training_provenance[0]["example_count"], 2)

        by_sa_graph = weak_graph_fixture(license_id="CC-BY-SA-4.0")
        by_sa_examples = (
            weak_example("by-sa-positive", 1, license_id="CC-BY-SA-4.0", manifest_sha256="e" * 64),
            weak_example("by-sa-negative", 0, license_id="CC-BY-SA-4.0", manifest_sha256="e" * 64),
        )
        with self.assertRaisesRegex(ValueError, "cannot mix license cohorts"):
            model.fit_weak(by_sa_graph, by_sa_examples, epochs=1)

    def test_gold_fit_does_not_accept_weak_dto(self):
        graph = graph_fixture()
        model = ParallelSparseHyperedgeModel.initialize(graph, dimension=8, max_order=4)
        with self.assertRaisesRegex(ValueError, "M19/M1/M2 admitted examples only"):
            model.fit(graph, (weak_example("weak", 1), weak_example("weak-2", 0)))

    def test_weak_fit_rejects_reviewed_evidence_and_gold_status(self):
        with self.assertRaisesRegex(ValueError, "cannot consume reviewed evidence"):
            weak_example("reviewed", 1).validate(weak_graph_fixture(reviewed=True), max_order=4)
        with self.assertRaisesRegex(ValueError, "weak/pseudo/unreviewed"):
            weak_example("gold-status", 1, status="gold").validate(weak_graph_fixture(), max_order=4)

    def test_weak_lane_requires_explicit_training_permission_and_license_obligations(self):
        from dataclasses import replace
        graph = weak_graph_fixture()
        with self.assertRaisesRegex(ValueError, "explicitly permit training"):
            replace(weak_example("no-permission", 1), training_permitted=False).validate(graph, max_order=4)
        with self.assertRaisesRegex(ValueError, "retain attribution"):
            replace(
                weak_example("no-attribution", 1),
                license_id="CC-BY-4.0", attribution_required=False,
            ).validate(graph, max_order=4)
        with self.assertRaisesRegex(ValueError, "retain share-alike"):
            replace(
                weak_example("no-share-alike", 1),
                license_id="CC-BY-SA-4.0", attribution_required=True,
                share_alike_required=False,
            ).validate(graph, max_order=4)

    def test_gold_and_weak_training_lanes_cannot_mutate_the_same_model(self):
        weak_graph = weak_graph_fixture()
        weak_model = ParallelSparseHyperedgeModel.initialize(
            weak_graph, dimension=8, max_order=4, require_reviewed=False,
        )
        weak_model.fit_weak(
            weak_graph,
            (weak_example("weak-a", 0), weak_example("weak-b", 1)),
            epochs=1,
        )
        gold_graph = graph_fixture()
        with self.assertRaisesRegex(ValueError, "Gold fit cannot update"):
            weak_model.fit(gold_graph, (
                admitted_train_example("gold-after-weak-a", 0),
                admitted_train_example("gold-after-weak-b", 1),
            ), epochs=1)
        with self.assertRaisesRegex(ValueError, "Gold evaluation cannot use"):
            weak_model.predict(gold_graph, admitted_train_example("gold-eval-after-weak", 1))

        gold_model = ParallelSparseHyperedgeModel.initialize(gold_graph, dimension=8, max_order=4)
        gold_model.fit(gold_graph, (
            admitted_train_example("gold-before-weak-a", 0),
            admitted_train_example("gold-before-weak-b", 1),
        ), epochs=1)
        with self.assertRaisesRegex(ValueError, "weak fit requires a model"):
            gold_model.fit_weak(
                weak_graph,
                (weak_example("weak-after-gold-a", 0), weak_example("weak-after-gold-b", 1)),
                epochs=1,
            )

    def test_weak_initialization_rejects_mixed_reviewed_and_unreviewed_graphs(self):
        with self.assertRaisesRegex(ValueError, "unreviewed evidence only"):
            ParallelSparseHyperedgeModel.initialize(
                weak_graph_fixture(reviewed=True), dimension=8, max_order=4,
                require_reviewed=False,
            )

    def test_default_initialization_still_rejects_unreviewed_graph(self):
        with self.assertRaisesRegex(ValueError, "unreviewed evidence"):
            ParallelSparseHyperedgeModel.initialize(weak_graph_fixture(), dimension=8, max_order=4)

    def test_ordered_slots_are_encoded_without_recurrent_state(self):
        graph = graph_fixture()
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=7,
            context_values=("season:spring",),
        )
        forward, *_ = model._forward_features(
            graph, ("r1", "r2", "r3"), ("season:spring",),
        )
        reverse, *_ = model._forward_features(
            graph, ("r3", "r2", "r1"), ("season:spring",),
        )
        self.assertNotEqual(forward, reverse)
        self.assertFalse(hasattr(model, "recurrent"))
        self.assertEqual(len(forward), (4 + 6 + 1) * 8)

    def test_numpy_backend_vectorizes_slots_pairs_and_hyperedge_with_scalar_parity(self):
        graph = graph_fixture(disconnected=True)
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=23,
        )
        relation_ids = ("r1", "r2", "r3")
        scalar = model._forward_features(graph, relation_ids, ())
        vectorized = model._forward_features_numpy(graph, relation_ids, ())
        self.assertEqual(scalar[3], vectorized[3])
        self.assertEqual(scalar[4], vectorized[4])
        for expected, actual in zip(scalar[0], vectorized[0]):
            self.assertAlmostEqual(expected, actual, places=12)
        query = NativeCompositionQuery(relation_ids, ())
        scalar_prediction = model.predict_query(graph, query)
        numpy_prediction = model.predict_query(graph, query, backend="numpy")
        self.assertEqual(scalar_prediction["decision"], numpy_prediction["decision"])
        for label in ("0", "1", "2"):
            self.assertAlmostEqual(
                scalar_prediction["probabilities"][label],
                numpy_prediction["probabilities"][label],
                places=12,
            )

    def test_nonadjacent_relations_form_a_direct_high_order_hyperedge(self):
        graph = graph_fixture(disconnected=True)
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=11,
        )
        features, projected, *_ = model._forward_features(
            graph, ("r1", "r2", "r3"), (),
        )
        self.assertEqual(len(projected), 3)
        # All three pair slots are populated despite no shared-symbol path.
        pair_offset = model.max_order * model.dimension
        pair_count = 3
        pair_values = features[pair_offset:pair_offset + pair_count * model.dimension]
        self.assertTrue(any(value != 0.0 for value in pair_values))
        high_offset = pair_offset + (
            model.max_order * (model.max_order - 1) // 2
        ) * model.dimension
        self.assertTrue(any(value != 0.0 for value in features[high_offset:]))

    def test_query_scores_unconnected_relation_slots_without_gold_or_path_gate(self):
        graph = graph_fixture(disconnected=True)
        model = ParallelSparseHyperedgeModel.initialize(graph, dimension=8, seed=3)
        result = model.predict_query(
            graph, NativeCompositionQuery(("r1", "r2", "r3"), ()),
        )
        self.assertEqual(result["model_type"], MODEL_TYPE)
        self.assertEqual(result["interaction"], "all_pairs_plus_full_order_hyperedge")
        self.assertEqual(result["gold_status"], "not_gold")
        self.assertEqual(result["ordered_relation_ids"], ["r1", "r2", "r3"])

    def test_factor_gradient_matches_central_finite_difference(self):
        graph = graph_fixture()
        examples = (
            admitted_train_example("gradient-positive", 1),
            admitted_train_example("gradient-negative", 0),
        )
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=37,
        )
        relation_ids = examples[0].order.relation_ids
        context = examples[0].context
        target = examples[0].label.label
        learning_rate = 1e-3
        epsilon = 1e-5
        original = model.factors[0][0]

        def single_example_loss(parameter):
            model.factors[0][0] = parameter
            features, *_ = model._forward_features(graph, relation_ids, context)
            return -math.log(model._probabilities(features)[target])

        loss_plus = single_example_loss(original + epsilon)
        loss_minus = single_example_loss(original - epsilon)
        model.factors[0][0] = original
        numerical_gradient = (loss_plus - loss_minus) / (2.0 * epsilon)
        self.assertGreater(abs(numerical_gradient), 1e-9)
        expected = original - learning_rate * numerical_gradient
        first_forward = model._forward_features(graph, relation_ids, context)

        # Keep the deterministic first sample, then stop immediately after its
        # SGD update so the assertion isolates one analytic gradient step.
        with patch("prototype.classiang_native_parallel.random.Random") as random_factory:
            random_factory.return_value.shuffle.side_effect = lambda values: None
            with patch.object(
                model, "_forward_features",
                side_effect=[first_forward, RuntimeError("stop after one update")],
            ):
                with self.assertRaisesRegex(RuntimeError, "stop after one update"):
                    model.fit(
                        graph, examples, epochs=1, learning_rate=learning_rate,
                        l2=0.0, seed=0,
                    )

        self.assertAlmostEqual(model.factors[0][0], expected, delta=2e-8)

    def test_training_updates_factorized_parameters_and_checkpoint_roundtrips(self):
        graph = graph_fixture()
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=5,
            context_values=("season:spring",),
        )
        before = [row[:] for row in model.factors]
        label = CompositionLabel(
            example_id="parallel-train-1", group_id="group-1",
            source_family="family1", relation_ids=("r1", "r2"),
            evidence_ids=("e1", "e2"), label=1, reviewed=True,
            label_basis="ai_reviewed_pair", reviewer_id="reviewer-1", reviewer_ids=("reviewer-1", "ai-reviewer-peer"), ai_review_provenance_sha256="c" * 64,
            adjudication_id="adjudicator-1", scope="ordered-mechanism",
            conditions=("unconditional",), annotation_schema_version=2,
            composition_order=("r1", "r2"),
            composition_order_evidence_ids=("e1", "e2"),
        )
        receipt = NativeGoldAdmissionReceipt(
            example_id="parallel-train-1", case_id="group-1", split="train",
            source_lineage=("work-1", "edition-1", "witness-1"),
            native_evidence_ids=("e1", "e2"), m1_reference_count=2,
            verified_span_count=2, m2_record_sha256="a" * 64,
            m2_verification_sha256="b" * 64,
            ai_review_provenance_sha256="c" * 64,
        )
        order = OrderAdjudication(
            relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
            reviewer_id="reviewer-1", adjudicator_id="adjudicator-1",
            scope="ordered-mechanism",
        )
        example = AdmittedCompositionExample(label, receipt, order, ("season:spring",))
        negative_label = CompositionLabel(
            example_id="parallel-train-2", group_id="group-negative",
            source_family="family1", relation_ids=("r1", "r2"),
            evidence_ids=("e1", "e2"), label=0, reviewed=True,
            label_basis="ai_reviewed_pair", reviewer_id="reviewer-3", reviewer_ids=("reviewer-3", "ai-reviewer-peer"), ai_review_provenance_sha256="c" * 64,
            adjudication_id="adjudicator-3", scope="ordered-mechanism",
            conditions=("unconditional",), annotation_schema_version=2,
            composition_order=("r1", "r2"),
            composition_order_evidence_ids=("e1", "e2"),
        )
        negative_receipt = NativeGoldAdmissionReceipt(
            example_id="parallel-train-2", case_id="group-negative", split="train",
            source_lineage=("work-3", "edition-3", "witness-3"),
            native_evidence_ids=("e1", "e2"), m1_reference_count=2,
            verified_span_count=2, m2_record_sha256="e" * 64,
            m2_verification_sha256="f" * 64,
            ai_review_provenance_sha256="c" * 64,
        )
        negative_order = OrderAdjudication(
            relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
            reviewer_id="reviewer-3", adjudicator_id="adjudicator-3",
            scope="ordered-mechanism",
        )
        negative_example = AdmittedCompositionExample(
            negative_label, negative_receipt, negative_order, ("season:spring",)
        )
        losses = model.fit(
            graph, (example, negative_example), epochs=3, learning_rate=0.01, seed=2
        )
        self.assertEqual(len(losses), 3)
        self.assertNotEqual(before, model.factors)
        prediction = model.predict(graph, example)
        shared_metrics = _summarize_test_predictions((example,), (prediction,))
        self.assertIn("test_decision_coverage", shared_metrics)
        self.assertEqual(prediction["order_basis"], "M19_adjudicated_Gold_order")
        for row in model.output_weights:
            for column in range(len(row)):
                row[column] = 0.0
        model.output_weights[0][model.dimension] = -0.5
        model.output_weights[1][model.dimension] = 0.5
        model.output_bias = [2.0, -2.0, 0.0]
        before_position = model.position_bias[1][:]
        revision = model.revise_from_counterexample(
            graph, example, responsible_relation_id="r2", epochs=1,
            learning_rate=0.005,
        )
        self.assertEqual(revision.responsible_relation_id, "r2")
        self.assertEqual(revision.hop_index, 1)
        self.assertGreater(revision.before_probabilities[0], revision.before_probabilities[1])
        self.assertNotEqual(before_position, model.position_bias[1])
        self.assertEqual(
            model.revision_history[-1]["m2_verification_sha256"],
            receipt.m2_verification_sha256,
        )
        validation_label = CompositionLabel(
            example_id="parallel-validation-1", group_id="group-2",
            source_family="family1", relation_ids=("r1", "r2"),
            evidence_ids=("e1", "e2"), label=1, reviewed=True,
            label_basis="ai_reviewed_pair", reviewer_id="reviewer-2", reviewer_ids=("reviewer-2", "ai-reviewer-peer"), ai_review_provenance_sha256="c" * 64,
            adjudication_id="adjudicator-2", scope="ordered-mechanism",
            conditions=("unconditional",), annotation_schema_version=2,
            composition_order=("r1", "r2"),
            composition_order_evidence_ids=("e1", "e2"),
        )
        validation_receipt = NativeGoldAdmissionReceipt(
            example_id="parallel-validation-1", case_id="group-2", split="validation",
            source_lineage=("work-2", "edition-2", "witness-2"),
            native_evidence_ids=("e1", "e2"), m1_reference_count=2,
            verified_span_count=2, m2_record_sha256="c" * 64,
            m2_verification_sha256="d" * 64,
            ai_review_provenance_sha256="c" * 64,
        )
        validation_order = OrderAdjudication(
            relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
            reviewer_id="reviewer-2", adjudicator_id="adjudicator-2",
            scope="ordered-mechanism",
        )
        validation_example = AdmittedCompositionExample(
            validation_label, validation_receipt, validation_order, ("season:spring",)
        )
        with self.assertRaisesRegex(ValueError, "train split only"):
            model.fit(graph, (validation_example,), epochs=1)
        calibration = model.calibrate(graph, (validation_example,), target_coverage=0.8)
        self.assertEqual(calibration["calibration_split"], "validation")
        self.assertEqual(calibration["validation_examples"], 1)
        self.assertEqual(model.minimum_vocabulary_coverage, 0.8)
        self.assertEqual(model.target_decision_coverage, 0.8)
        self.assertEqual(calibration["achieved_coverage"], 1.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "parallel.json"
            digest = model.save(path)
            restored = ParallelSparseHyperedgeModel.load(path)
            self.assertEqual(restored.to_dict(), model.to_dict())
            self.assertEqual(len(digest), 64)
            query = NativeCompositionQuery(("r1", "r2"), ("season:spring",))
            self.assertEqual(
                restored.predict_query(graph, query),
                model.predict_query(graph, query),
            )

    def test_fit_updates_parameters_on_three_way_disconnected_composition(self):
        graph = graph_fixture(disconnected=True)
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=19,
        )
        high_offset = (
            model.max_order + model.max_order * (model.max_order - 1) // 2
        ) * model.dimension
        for row in model.output_weights:
            for column in range(len(row)):
                row[column] = 0.0
        for coordinate in range(model.dimension):
            model.output_weights[0][high_offset + coordinate] = -0.5
            model.output_weights[1][high_offset + coordinate] = 0.5
        before = [row[:] for row in model.factors]
        examples = []
        for index, label_value in enumerate((0, 1)):
            example_id = f"three-way-{index}"
            group_id = f"three-way-group-{index}"
            evidence_ids = ("e1", "e2", "e3")
            label = CompositionLabel(
                example_id=example_id, group_id=group_id,
                source_family="family1", relation_ids=("r1", "r2", "r3"),
                evidence_ids=evidence_ids, label=label_value, reviewed=True,
                label_basis="ai_reviewed_pair", reviewer_id=f"reviewer-{index}", reviewer_ids=(f"reviewer-{index}", "ai-reviewer-peer"), ai_review_provenance_sha256="c" * 64,
                adjudication_id=f"adjudicator-{index}", scope="three-way-mechanism",
                conditions=("unconditional",), annotation_schema_version=2,
                composition_order=("r1", "r2", "r3"),
                composition_order_evidence_ids=evidence_ids,
            )
            receipt = NativeGoldAdmissionReceipt(
                example_id=example_id, case_id=group_id, split="train",
                source_lineage=(f"work-{index}", f"edition-{index}", f"witness-{index}"),
                native_evidence_ids=evidence_ids, m1_reference_count=3,
                verified_span_count=3,
                m2_record_sha256=str(index + 1) * 64,
                m2_verification_sha256=str(index + 3) * 64,
                ai_review_provenance_sha256="c" * 64,
            )
            order = OrderAdjudication(
                relation_ids=("r1", "r2", "r3"), evidence_ids=evidence_ids,
                reviewer_id=f"reviewer-{index}", adjudicator_id=f"adjudicator-{index}",
                scope="three-way-mechanism",
            )
            examples.append(AdmittedCompositionExample(label, receipt, order))
        losses = model.fit(graph, tuple(examples), epochs=4, learning_rate=0.01, seed=3)
        self.assertEqual(len(losses), 4)
        self.assertNotEqual(before, model.factors)
        features, projected, *_ = model._forward_features(
            graph, ("r1", "r2", "r3"), (),
        )
        self.assertEqual(len(projected), 3)
        high_offset = (
            model.max_order + model.max_order * (model.max_order - 1) // 2
        ) * model.dimension
        self.assertTrue(any(value != 0.0 for value in features[high_offset:]))

    def test_predict_many_is_independent_and_order_preserving(self):
        graph = graph_fixture()
        model = ParallelSparseHyperedgeModel.initialize(graph, dimension=8, seed=9)
        queries = (
            NativeCompositionQuery(("r1", "r2"), ()),
            NativeCompositionQuery(("r2", "r1"), ()),
        )
        results = model.predict_many(graph, queries)
        self.assertEqual(
            [row["ordered_relation_ids"] for row in results],
            [["r1", "r2"], ["r2", "r1"]],
        )
        self.assertEqual(results, [model.predict_query(graph, item) for item in queries])


    def test_checkpoint_rejects_nonfinite_classifier_and_factor_parameters(self):
        graph = graph_fixture()
        model = ParallelSparseHyperedgeModel.initialize(graph, dimension=8, seed=31)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-parallel.json"
            payload = model.to_dict()
            payload["factors"][0][0] = float("nan")
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite or non-numeric"):
                ParallelSparseHyperedgeModel.load(path)

            payload = model.to_dict()
            payload["output_weights"][1][0] = float("inf")
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "non-finite or non-numeric"):
                ParallelSparseHyperedgeModel.load(path)

    def test_checkpoint_rejects_invalid_vocabulary_and_architecture_dimensions(self):
        graph = graph_fixture()
        model = ParallelSparseHyperedgeModel.initialize(graph, dimension=8, seed=37)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid-parallel.json"
            payload = model.to_dict()
            payload["vocabulary"].append(payload["vocabulary"][0])
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "vocabulary/embedding keys"):
                ParallelSparseHyperedgeModel.load(path)

            payload = model.to_dict()
            payload["max_order"] = 1
            path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "max_order"):
                ParallelSparseHyperedgeModel.load(path)


class ContextInterventionEvaluationTests(unittest.TestCase):
    def _example(self, example_id, context, label):
        composition = CompositionLabel(
            example_id=example_id, group_id="paired-group",
            source_family="family1", relation_ids=("r1", "r2"),
            evidence_ids=("e1", "e2"), label=label, reviewed=True,
            label_basis="ai_reviewed_pair", reviewer_id="reviewer-1", reviewer_ids=("reviewer-1", "ai-reviewer-peer"), ai_review_provenance_sha256="c" * 64,
            adjudication_id="adjudicator-1", scope="context-intervention",
            conditions=("matched-relation-order",), annotation_schema_version=2,
            composition_order=("r1", "r2"),
            composition_order_evidence_ids=("e1", "e2"),
        )
        receipt = NativeGoldAdmissionReceipt(
            example_id=example_id, case_id="paired-group", split="test",
            source_lineage=("work-1", "edition-1", "witness-1"),
            native_evidence_ids=("e1", "e2"), m1_reference_count=2,
            verified_span_count=2, m2_record_sha256="a" * 64,
            m2_verification_sha256="b" * 64,
            ai_review_provenance_sha256="c" * 64,
        )
        order = OrderAdjudication(
            relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
            reviewer_id="reviewer-1", adjudicator_id="adjudicator-1",
            scope="context-intervention",
        )
        return AdmittedCompositionExample(composition, receipt, order, context)

    def test_heldout_context_intervention_holds_order_and_lineage_fixed(self):
        graph = graph_fixture()
        base = self._example("base-1", ("season:spring",), 1)
        changed = self._example("intervened-1", ("season:winter",), 1)
        pair = ContextInterventionPair(
            "pair-1", base, changed, "replace spring with winter",
            ("season:spring", "season:winter"),
        )
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=9,
            context_values=("season:spring", "season:winter"),
        )
        report = evaluate_context_interventions(model, graph, (pair,))
        self.assertEqual(report["pair_count"], 1)
        self.assertFalse(report["causal_identification_claim"])
        self.assertFalse(report["gold_generation"])
        self.assertIn("prediction_change_rate", report)
        self.assertIn("mean_probability_l1_delta", report)

    def test_context_intervention_rejects_paired_source_family_mismatch_after_member_admission(self):
        graph = graph_fixture()
        base = self._example("base-review", ("season:spring",), 1)
        changed = self._example("changed-review", ("season:winter",), 1)
        changed_label = CompositionLabel(
            example_id="changed-review", group_id="paired-group",
            source_family="family2", relation_ids=("r1", "r2"),
            evidence_ids=("e1", "e2"), label=1, reviewed=True,
            label_basis="ai_reviewed_pair", reviewer_id="reviewer-1", reviewer_ids=("reviewer-1", "ai-reviewer-peer"), ai_review_provenance_sha256="c" * 64,
            adjudication_id="adjudicator-1", scope="context-intervention",
            conditions=("matched-relation-order",), annotation_schema_version=2,
            composition_order=("r1", "r2"),
            composition_order_evidence_ids=("e1", "e2"),
        )
        changed = AdmittedCompositionExample(
            changed_label, changed.receipt, base.order, changed.context,
        )
        pair = ContextInterventionPair(
            "pair-review", base, changed, "replace spring with winter",
            ("season:spring", "season:winter"),
        )
        # Each admitted example normally validates its evidence-family binding first.
        # Stub that member-level gate here to isolate the pair-level invariant: two
        # otherwise admitted records must not be paired across source families.
        with patch.object(AdmittedCompositionExample, "validate", return_value=None):
            with self.assertRaisesRegex(ValueError, "same independent review"):
                pair.validate(graph)

    def test_context_intervention_reports_label_controlled_sensitivity(self):
        graph = graph_fixture()
        base = self._example("base-metrics", ("season:spring",), 1)
        changed = self._example("intervened-metrics", ("season:winter",), 1)
        pair = ContextInterventionPair(
            "pair-metrics", base, changed, "replace spring with winter",
            ("season:spring", "season:winter"),
        )
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=12,
            context_values=("season:spring", "season:winter"),
        )
        report = evaluate_context_interventions(model, graph, (pair,))
        self.assertEqual(report["gold_label_change_rate"], 0.0)
        self.assertEqual(report["unchanged_gold_pair_count"], 1)
        self.assertIsNotNone(report["prediction_change_rate_when_gold_unchanged"])
        self.assertEqual(sum(report["prediction_transition_counts"].values()), 1)

    def test_context_intervention_rejects_incomplete_or_wrong_delta(self):
        graph = graph_fixture()
        base = self._example("base-2", ("season:spring",), 1)
        changed = self._example("intervened-2", ("season:winter",), 1)
        pair = ContextInterventionPair(
            "pair-2", base, changed, "replace spring with winter",
            ("season:winter",),
        )
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=4, seed=10,
            context_values=("season:spring", "season:winter"),
        )
        with self.assertRaisesRegex(ValueError, "exact context symmetric difference"):
            evaluate_context_interventions(model, graph, (pair,))


if __name__ == "__main__":
    unittest.main()
