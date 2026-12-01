import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_admission import NativeGoldAdmissionReceipt
from prototype.classiang_native_foundation import (
    MODEL_TYPE, NativeClassiangFoundationModel, ReviewedTaskAnnotation,
    task_annotation_provenance_sha256,
)
from prototype.classiang_native_learning import CompositionLabel
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample, NativeCompositionQuery, OrderAdjudication,
)
from prototype.classiang_native_parallel import ParallelSparseHyperedgeModel


def _graph():
    evidence = (
        EvidenceRef("e1", "src1", "family1", "p.1", "CC-BY-4.0", True),
        EvidenceRef("e2", "src2", "family1", "p.2", "CC-BY-4.0", True),
    )
    symbols = (
        Symbol("a", "natural", "agent", (("kind", "active"),), ("e1",)),
        Symbol("b", "natural", "object", (("kind", "passive"),), ("e1",)),
        Symbol("c", "natural", "state", (("kind", "changed"),), ("e2",)),
    )
    relations = (
        Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("e1",)),
        Relation("r2", "transforms", (("source", "b"), ("result", "c")), ("e2",)),
    )
    return SymbolGraph(evidence, symbols, relations)


def _example(example_id, label, context):
    composition = CompositionLabel(
        example_id=example_id,
        group_id=example_id,
        source_family="family1",
        relation_ids=("r1", "r2"),
        evidence_ids=("e1", "e2"),
        label=label,
        reviewed=True,
        label_basis="ai_reviewed_pair",
        reviewer_id="reviewer-1",
        adjudication_id="adjudicator-1",
        reviewer_ids=("reviewer-1", "reviewer-1b"),
        ai_review_provenance_sha256="d" * 64,
        scope="native-foundation-smoke",
        conditions=("unconditional",),
        annotation_schema_version=2,
        composition_order=("r1", "r2"),
        composition_order_evidence_ids=("e1", "e2"),
    )
    receipt = NativeGoldAdmissionReceipt(
        example_id=example_id,
        case_id=example_id,
        split="train",
        source_lineage=(f"work-{example_id}", f"edition-{example_id}", f"witness-{example_id}"),
        native_evidence_ids=("e1", "e2"),
        m1_reference_count=2,
        verified_span_count=2,
        m2_record_sha256="a" * 64,
        m2_verification_sha256=("b" if label == 0 else "c") * 64,
        ai_review_provenance_sha256="d" * 64,
    )
    order = OrderAdjudication(
        relation_ids=("r1", "r2"),
        evidence_ids=("e1", "e2"),
        reviewer_id="reviewer-1",
        adjudicator_id="adjudicator-1",
        scope="native-foundation-smoke",
    )
    return AdmittedCompositionExample(composition, receipt, order, context)


def _task(example, task, label, *, reviewer="task-reviewer", adjudicator="task-adjudicator"):
    values = {
        "example_id": example.label.example_id,
        "task": task,
        "label": label,
        "source_family": example.label.source_family,
        "group_id": example.label.group_id,
        "evidence_ids": tuple(example.order.evidence_ids),
        "reviewer_id": reviewer,
        "adjudication_id": adjudicator,
        "scope": f"ai-review:{task}",
        "reviewer_ids": (reviewer, f"{reviewer}-blind-2"),
        "reviewer_invocation_ids": (f"{reviewer}-invocation-1", f"{reviewer}-invocation-2"),
        "adjudication_invocation_id": f"{adjudicator}-invocation",
        "model_provider": "test-provider",
        "reviewer_model_ids": ("test-model-a", "test-model-b"),
        "reviewer_model_versions": ("v1", "v1"),
        "adjudicator_model_id": "test-adjudicator-model",
        "adjudicator_model_version": "v1",
        "label_basis": "ai_reviewed_task",
        "reviewed": True,
    }
    values["ai_review_provenance_sha256"] = task_annotation_provenance_sha256(values)
    return ReviewedTaskAnnotation(**values)


def _validation_graph():
    evidence = (
        EvidenceRef("e3", "src3", "family2", "p.3", "CC-BY-4.0", True),
        EvidenceRef("e4", "src4", "family2", "p.4", "CC-BY-4.0", True),
    )
    symbols = (
        Symbol("va", "natural", "agent", (("kind", "active"),), ("e3",)),
        Symbol("vb", "natural", "object", (("kind", "passive"),), ("e3",)),
        Symbol("vc", "natural", "state", (("kind", "changed"),), ("e4",)),
    )
    relations = (
        Relation("r1", "initiates", (("agent", "va"), ("patient", "vb")), ("e3",)),
        Relation("r2", "transforms", (("source", "vb"), ("result", "vc")), ("e4",)),
    )
    return SymbolGraph(evidence, symbols, relations)


def _validation_example(example_id, label, context):
    composition = CompositionLabel(
        example_id=example_id,
        group_id=example_id,
        source_family="family2",
        relation_ids=("r1", "r2"),
        evidence_ids=("e3", "e4"),
        label=label,
        reviewed=True,
        label_basis="ai_reviewed_pair",
        reviewer_id="reviewer-2",
        adjudication_id="adjudicator-2",
        reviewer_ids=("reviewer-2", "reviewer-2b"),
        ai_review_provenance_sha256="d" * 64,
        scope="native-foundation-validation",
        conditions=("unconditional",),
        annotation_schema_version=2,
        composition_order=("r1", "r2"),
        composition_order_evidence_ids=("e3", "e4"),
    )
    receipt = NativeGoldAdmissionReceipt(
        example_id=example_id,
        case_id=example_id,
        split="validation",
        source_lineage=("work-validation", "edition-validation", "witness-validation"),
        native_evidence_ids=("e3", "e4"),
        m1_reference_count=2,
        verified_span_count=2,
        m2_record_sha256="d" * 64,
        m2_verification_sha256=("e" if label == 0 else "f") * 64,
        ai_review_provenance_sha256="d" * 64,
    )
    order = OrderAdjudication(
        relation_ids=("r1", "r2"),
        evidence_ids=("e3", "e4"),
        reviewer_id="reviewer-2",
        adjudicator_id="adjudicator-2",
        scope="native-foundation-validation",
    )
    return AdmittedCompositionExample(composition, receipt, order, context)


class NativeClassiangFoundationTests(unittest.TestCase):
    def test_multitask_training_inference_and_checkpoint_roundtrip(self):
        graph = _graph()
        examples = (
            _example("ex-1", 1, ("season:spring",)),
            _example("ex-2", 0, ("season:winter",)),
        )
        model = NativeClassiangFoundationModel.initialize(
            graph,
            task_label_spaces={
                "aspect_selection": ("function", "shape"),
                "transfer_validity": ("valid", "invalid"),
            },
            dimension=8,
            max_order=4,
            seed=31,
            context_values=("season:spring", "season:winter"),
        )
        initial_embeddings = {key: value[:] for key, value in model.embeddings.items()}
        self.assertNotIsInstance(model, ParallelSparseHyperedgeModel)
        report = model.fit_foundation(
            graph,
            examples,
            {
                "aspect_selection": {
                    "ex-1": _task(examples[0], "aspect_selection", "function"),
                    "ex-2": _task(examples[1], "aspect_selection", "shape"),
                },
                "transfer_validity": {
                    "ex-1": _task(examples[0], "transfer_validity", "valid"),
                    "ex-2": _task(examples[1], "transfer_validity", "invalid"),
                },
            },
            epochs=3,
            seed=31,
        )
        self.assertEqual(report["model_type"], MODEL_TYPE)
        self.assertTrue(report["joint_shared_encoder_optimization"])
        self.assertNotEqual(model.to_dict()["model_type"], ParallelSparseHyperedgeModel.initialize(graph, dimension=8, max_order=4, seed=31, context_values=("season:spring", "season:winter")).to_dict()["model_type"])
        self.assertNotEqual(initial_embeddings, model.embeddings)
        self.assertEqual(set(report["task_reports"]), {"aspect_selection", "transfer_validity"})
        prediction = model.predict_query(
            graph,
            NativeCompositionQuery(("r1", "r2"), ("season:spring",)),
        )
        self.assertEqual(prediction["model_type"], MODEL_TYPE)
        self.assertEqual(prediction["model_version"], 2)
        self.assertEqual(set(prediction["task_predictions"]), {"aspect_selection", "transfer_validity"})
        self.assertIn(prediction["task_predictions"]["aspect_selection"]["predicted_label"], ("function", "shape"))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "foundation.json"
            digest = model.save(path)
            restored = NativeClassiangFoundationModel.load(path)
            self.assertEqual(restored.to_dict(), model.to_dict())
            self.assertEqual(restored.predict_query(
                graph, NativeCompositionQuery(("r1", "r2"), ("season:spring",))
            )["task_predictions"], prediction["task_predictions"])
            self.assertEqual(len(digest), 64)

    def test_task_targets_jointly_change_shared_encoder_parameters(self):
        graph = _graph()
        examples = (
            _example("joint-1", 1, ("season:spring",)),
            _example("joint-2", 0, ("season:winter",)),
        )
        first = NativeClassiangFoundationModel.initialize(
            graph, task_label_spaces={"aspect": ("function", "shape")},
            dimension=8, max_order=4, seed=73,
            context_values=("season:spring", "season:winter"),
        )
        second = NativeClassiangFoundationModel.initialize(
            graph, task_label_spaces={"aspect": ("function", "shape")},
            dimension=8, max_order=4, seed=73,
            context_values=("season:spring", "season:winter"),
        )
        first.fit_foundation(
            graph, examples,
            {"aspect": {
                "joint-1": _task(examples[0], "aspect", "function"),
                "joint-2": _task(examples[1], "aspect", "shape"),
            }},
            epochs=2, seed=73,
        )
        second.fit_foundation(
            graph, examples,
            {"aspect": {
                "joint-1": _task(examples[0], "aspect", "shape"),
                "joint-2": _task(examples[1], "aspect", "function"),
            }},
            epochs=2, seed=73,
        )
        self.assertNotEqual(first.embeddings, second.embeddings)
        self.assertNotEqual(first.slot_projection, second.slot_projection)

    def test_evidence_bound_task_update_freezes_shared_encoder_and_versions_model(self):
        graph = _graph()
        examples = (
            _example("ex-1", 1, ("season:spring",)),
            _example("ex-2", 0, ("season:winter",)),
        )
        model = NativeClassiangFoundationModel.initialize(
            graph,
            task_label_spaces={"aspect_selection": ("function", "shape")},
            dimension=8,
            max_order=4,
            seed=37,
            context_values=("season:spring", "season:winter"),
        )
        model.fit_foundation(
            graph,
            examples,
            {"aspect_selection": {
                "ex-1": _task(examples[0], "aspect_selection", "function"),
                "ex-2": _task(examples[1], "aspect_selection", "shape"),
            }},
            epochs=2,
            seed=37,
        )
        before = {
            "embeddings": {key: value[:] for key, value in model.embeddings.items()},
            "slot_projection": [row[:] for row in model.slot_projection],
            "position_embeddings": [row[:] for row in model.position_embeddings],
        }
        report = model.update_task_heads(
            graph,
            examples,
            {"aspect_selection": {
                "ex-1": _task(examples[0], "aspect_selection", "shape"),
                "ex-2": _task(examples[1], "aspect_selection", "function"),
            }},
            epochs=2,
            seed=41,
        )
        self.assertEqual(report["update"]["previous_model_version"], 2)
        self.assertEqual(report["update"]["model_version"], 3)
        self.assertTrue(report["update"]["shared_encoder_frozen"])
        self.assertEqual(before["embeddings"], model.embeddings)
        self.assertEqual(before["slot_projection"], model.slot_projection)
        self.assertEqual(before["position_embeddings"], model.position_embeddings)
        self.assertEqual(len(model.update_history), 1)
        self.assertEqual(
            [row["m2_verification_sha256"] for row in model.update_history[0]["evidence_records"]],
            ["c" * 64, "b" * 64],
        )

    def test_task_heads_calibrate_only_on_disjoint_validation_family(self):
        graph = _graph()
        examples = (
            _example("ex-1", 1, ("season:spring",)),
            _example("ex-2", 0, ("season:winter",)),
        )
        model = NativeClassiangFoundationModel.initialize(
            graph,
            task_label_spaces={"aspect_selection": ("function", "shape")},
            dimension=8,
            max_order=4,
            seed=43,
            context_values=("season:spring", "season:winter"),
        )
        model.fit_foundation(
            graph,
            examples,
            {"aspect_selection": {
                "ex-1": _task(examples[0], "aspect_selection", "function"),
                "ex-2": _task(examples[1], "aspect_selection", "shape"),
            }},
            epochs=2,
            seed=43,
        )
        validation_graph = _validation_graph()
        validation = (
            _validation_example("val-1", 1, ("season:spring",)),
            _validation_example("val-2", 0, ("season:winter",)),
        )
        report = model.calibrate_task_heads(
            validation_graph,
            validation,
            {"aspect_selection": {
                "val-1": _task(validation[0], "aspect_selection", "function"),
                "val-2": _task(validation[1], "aspect_selection", "shape"),
            }},
            target_coverage=0.5,
        )
        self.assertEqual(report["aspect_selection"]["calibration_split"], "validation")
        self.assertGreaterEqual(report["aspect_selection"]["achieved_coverage"], 0.5)
        prediction = model.predict_query(
            validation_graph,
            NativeCompositionQuery(("r1", "r2"), ("season:spring",)),
        )
        self.assertIn(
            prediction["task_predictions"]["aspect_selection"]["decision_status"],
            ("classified", "abstained"),
        )

    def test_task_labels_require_independent_review_and_admitted_evidence(self):
        graph = _graph()
        examples = (
            _example("ex-1", 1, ("season:spring",)),
            _example("ex-2", 0, ("season:winter",)),
        )
        model = NativeClassiangFoundationModel.initialize(
            graph, task_label_spaces={"aspect": ("function", "shape")},
            dimension=8, max_order=4,
        )
        invalid = ReviewedTaskAnnotation(
            example_id="ex-1", task="aspect", label="function",
            source_family="family1", group_id="ex-1",
            evidence_ids=("not-admitted",), reviewer_id="reviewer",
            adjudication_id="adjudicator", scope="task-review",
            reviewer_ids=("reviewer", "reviewer-2"),
            reviewer_invocation_ids=("invoke-1", "invoke-2"),
            adjudication_invocation_id="invoke-adjudicator",
            model_provider="test-provider",
            reviewer_model_ids=("model-a", "model-b"),
            reviewer_model_versions=("v1", "v1"),
            adjudicator_model_id="model-c",
            adjudicator_model_version="v1",
            ai_review_provenance_sha256="e" * 64,
        )
        before = model.to_dict()
        with self.assertRaisesRegex(ValueError, "admitted for its example"):
            model.fit_foundation(
                graph, examples,
                {"aspect": {
                    "ex-1": invalid,
                    "ex-2": _task(examples[1], "aspect", "shape"),
                }},
                epochs=1,
            )
        self.assertEqual(model.to_dict(), before)

    def test_task_update_rejects_non_train_receipt(self):
        graph = _graph()
        example = _example("ex-1", 1, ("season:spring",))
        model = NativeClassiangFoundationModel.initialize(
            graph, task_label_spaces={"aspect": ("a", "b")},
            dimension=8, max_order=4, context_values=("season:spring",),
        )
        validation_receipt = NativeGoldAdmissionReceipt(
            example_id="ex-1", case_id="ex-1", split="validation",
            source_lineage=("w", "e", "v"), native_evidence_ids=("e1", "e2"),
            m1_reference_count=2, verified_span_count=2,
            m2_record_sha256="a" * 64, m2_verification_sha256="b" * 64,
            ai_review_provenance_sha256="d" * 64,
        )
        example = AdmittedCompositionExample(
            example.label, validation_receipt, example.order, example.context,
        )
        with self.assertRaisesRegex(ValueError, "train-split"):
            model.update_task_heads(
                graph, (example,), {"aspect": {"ex-1": _task(example, "aspect", "a")}}, epochs=1,
            )



    def test_joint_composition_and_task_gradient_matches_finite_difference(self):
        graph = _graph()
        examples = (
            _example("fd-1", 1, ()),
            _example("fd-2", 0, ()),
        )
        model = NativeClassiangFoundationModel.initialize(
            graph,
            task_label_spaces={"aspect_selection": ("function", "shape")},
            dimension=4,
            max_order=2,
            seed=71,
        )
        task_targets = {"aspect_selection": {
            "fd-1": _task(examples[0], "aspect_selection", "function"),
            "fd-2": _task(examples[1], "aspect_selection", "shape"),
        }}

        def cross_entropy(logits, target):
            peak = max(logits)
            log_partition = peak + math.log(sum(math.exp(value - peak) for value in logits))
            return log_partition - logits[target]

        def joint_loss(candidate):
            features, *_ = candidate._forward_cache(
                graph, examples[0].order.relation_ids, examples[0].context,
            )
            composition_logits = [
                candidate.output_bias[index]
                + sum(weight * feature for weight, feature in zip(
                    candidate.output_weights[index], features,
                ))
                for index in range(3)
            ]
            head = candidate.task_heads["aspect_selection"]
            task_logits = [
                head["bias"][index]
                + sum(weight * feature for weight, feature in zip(
                    head["weights"][index], features,
                ))
                for index in range(len(head["labels"]))
            ]
            return (
                cross_entropy(composition_logits, examples[0].label.label)
                + cross_entropy(task_logits, head["labels"].index("function"))
            )

        learning_rate = 1e-3
        epsilon = 1e-5
        before = model.slot_projection[0][0]
        model.slot_projection[0][0] = before + epsilon
        plus = joint_loss(model)
        model.slot_projection[0][0] = before - epsilon
        minus = joint_loss(model)
        model.slot_projection[0][0] = before
        numeric_gradient = (plus - minus) / (2.0 * epsilon)
        self.assertGreater(abs(numeric_gradient), 1e-8)

        original_backprop = model._backprop_core
        captured = []

        class StopAfterFirstUpdate(RuntimeError):
            pass

        def capture_first_update(cache, feature_gradient, *, learning_rate, l2):
            original_backprop(
                cache, feature_gradient, learning_rate=learning_rate, l2=l2,
            )
            captured.append(model.slot_projection[0][0])
            raise StopAfterFirstUpdate()

        with patch(
            "prototype.classiang_native_foundation.random.Random.shuffle",
            lambda _rng, _values: None,
        ):
            with patch.object(model, "_backprop_core", side_effect=capture_first_update):
                with self.assertRaises(StopAfterFirstUpdate):
                    model.fit_foundation(
                        graph, examples, task_targets, epochs=1,
                        learning_rate=learning_rate, l2=0.0, seed=71,
                    )

        self.assertEqual(len(captured), 1)
        expected = before - learning_rate * numeric_gradient
        self.assertAlmostEqual(captured[0], expected, delta=1e-6)
        # The interrupted fit must still restore the full model state.
        self.assertEqual(model.slot_projection[0][0], before)

if __name__ == "__main__":
    unittest.main()
