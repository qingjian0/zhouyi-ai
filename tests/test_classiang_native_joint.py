import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_joint import (
        LANGUAGE_USE,
        STRUCTURE_USE,
        JointLossWeights,
        TorchNativeStructureEncoder,
        VerifiedJointTextBatch,
        joint_train_step,
        load_verified_joint_text_batch,
        load_joint_split_from_verified_admission,
        evaluate_joint_model,
        train_joint_epochs,
        load_joint_checkpoint,
        save_joint_checkpoint,
        project_graph_for_joint_split,
    )
    from prototype.classiang_native_language import (
        NativeClassiangLanguageModel,
        NativeLanguageConfig,
        encode_utf8_bytes,
    )
    from prototype.classiang_native_language_train import collate_token_windows
    from prototype.classiang_native_foundation import NativeStructureEncoder
    from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
    from prototype.classiang_native_admission import NativeGoldAdmissionReceipt
    from prototype.classiang_native_learning import CompositionLabel
    from prototype.classiang_native_operator_model import (
        AdmittedCompositionExample, OrderAdjudication,
    )
    JOINT_AVAILABLE = True
else:
    JOINT_AVAILABLE = False

def make_graph(source_family="family"):
    evidence = (
        EvidenceRef("e1", f"source-{source_family}", source_family, "p.1", "CC-BY-4.0", True),
        EvidenceRef("e2", f"source-{source_family}", source_family, "p.2", "CC-BY-4.0", True),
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


def make_example(example_id, group_id, label, context, *, source_family="family", split="train"):
    item = CompositionLabel(
        example_id=example_id, group_id=group_id, source_family=source_family,
        relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
        label=label, reviewed=True, label_basis="human_reviewed_pair",
        reviewer_id="reviewer", adjudication_id="adjudicator",
        scope="explicit-mechanism-order", conditions=("unconditional",),
        annotation_schema_version=2, composition_order=("r1", "r2"),
        composition_order_evidence_ids=("e1", "e2"),
    )
    receipt = NativeGoldAdmissionReceipt(
        example_id=example_id, case_id=group_id, split=split,
        source_lineage=(f"work-{source_family}", f"edition-{source_family}", f"witness-{source_family}"),
        native_evidence_ids=("e1", "e2"), m1_reference_count=2,
        verified_span_count=2, m2_record_sha256="a" * 64,
        m2_verification_sha256="b" * 64,
    )
    order = OrderAdjudication(
        relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
        reviewer_id="reviewer", adjudicator_id="adjudicator",
        scope="explicit-mechanism-order",
    )
    return AdmittedCompositionExample(item, receipt, order, context)


@unittest.skipUnless(JOINT_AVAILABLE, "optional PyTorch model extra is not installed")
class NativeJointGradientTests(unittest.TestCase):
    def test_joint_step_updates_both_native_branches_and_saves_combined_checkpoint(self):
        torch.manual_seed(11)
        graph = make_graph()
        contexts = (("season:spring",), ("season:autumn",))
        examples = (
            make_example("ex-1", "case-1", 1, contexts[0]),
            make_example("ex-2", "case-2", 0, contexts[1]),
        )
        encoder = NativeStructureEncoder.initialize(
            graph, dimension=8, max_order=2, seed=13,
            context_values=("season:spring", "season:autumn"),
        )
        structure_model = TorchNativeStructureEncoder(encoder, output_dimension=8)
        language_model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                vocab_size=259, d_model=8, n_layers=1, num_classiang_slots=2,
                max_seq_len=24, dropout=0.0,
            )
        )
        before = list(encoder.embeddings["context:season:spring"])
        rows = [encode_utf8_bytes("乾元亨利貞"), encode_utf8_bytes("坤元亨利貞")]
        input_ids = collate_token_windows(rows)

        with tempfile.TemporaryDirectory() as directory:
            admission_path = Path(directory) / "admission.jsonl"
            rights_path = Path(directory) / "rights.json"
            admission_path.write_bytes(b"preflight-bound-admission-snapshot")
            rights_path.write_bytes(b"dual-purpose-rights-snapshot")
            digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
            batch = VerifiedJointTextBatch(
                input_ids=input_ids,
                example_ids=("ex-1", "ex-2"),
                m1_chunk_ids=("e1", "e2"),
                span_sha256s=(
                    hashlib.sha256("乾元亨利貞".encode("utf-8")).hexdigest(),
                    hashlib.sha256("坤元亨利貞".encode("utf-8")).hexdigest(),
                ),
                split="train",
                admission_sha256=digest(admission_path),
                rights_sha256=digest(rights_path),
                required_uses=(LANGUAGE_USE, STRUCTURE_USE),
                native_preflight_sha256="c" * 64,
                rights_preflight_sha256="d" * 64,
            )
            optimizer = torch.optim.AdamW(
                list(language_model.parameters()) + list(structure_model.parameters()),
                lr=1e-3,
            )
            report = joint_train_step(
                language_model=language_model,
                structure_model=structure_model,
                graph=graph,
                examples=examples,
                batch=batch,
                optimizer=optimizer,
                admission_path=admission_path,
                rights_receipts_path=rights_path,
                weights=JointLossWeights(language=1.0, structure=1.0, alignment=0.25),
            )
            self.assertTrue(report["joint_gradient_path_verified"])
            self.assertGreater(report["language_gradient_norm"], 0)
            self.assertGreater(report["structure_gradient_norm"], 0)
            self.assertEqual(report["required_rights_uses"], [LANGUAGE_USE, STRUCTURE_USE])
            self.assertFalse(report["gold_generation"])
            self.assertFalse(report["locked_test_used"])
            self.assertNotEqual(before, encoder.embeddings["context:season:spring"])

            checkpoint = Path(directory) / "joint-model.pt"
            save_joint_checkpoint(
                language_model=language_model,
                structure_model=structure_model,
                path=checkpoint,
                last_batch_report=report,
            )
            self.assertTrue(checkpoint.is_file())
            self.assertGreater(checkpoint.stat().st_size, 0)




    def test_joint_split_adapter_reuses_canonical_admission_builder(self):
        graph = make_graph()
        example = make_example("adapter-1", "adapter-case", 1, ("season:spring",))
        batch = object()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            admissions = {
                split: root / f"{split}.jsonl"
                for split in ("train", "validation", "test")
            }
            rights = {
                split: root / f"{split}-rights.json"
                for split in ("train", "validation", "test")
            }
            for path in (*admissions.values(), *rights.values()):
                path.write_text("snapshot", encoding="utf-8")
            m1_database = root / "m1.sqlite3"
            m1_database.write_bytes(b"m1")
            resolver = object()
            native_report = {"schema_version": 1}
            with (
                patch(
                    "prototype.classiang_native_joint.build_examples_from_verified_admission",
                    return_value=(example,),
                ) as builder,
                patch(
                    "prototype.classiang_native_joint.load_verified_joint_text_batch",
                    return_value=batch,
                ) as loader,
            ):
                result_examples, result_batch = load_joint_split_from_verified_admission(
                    graph=graph,
                    labels=(example.label,),
                    admission_path=admissions["train"],
                    m1_database=m1_database,
                    train_admission_path=admissions["train"],
                    validation_admission_path=admissions["validation"],
                    test_admission_path=admissions["test"],
                    train_rights_receipts_path=rights["train"],
                    validation_rights_receipts_path=rights["validation"],
                    test_rights_receipts_path=rights["test"],
                    m1_resolver=resolver,
                    native_preflight_report=native_report,
                    max_seq_len=24,
                    split="train",
                )
            builder.assert_called_once_with(
                graph=graph,
                labels=(example.label,),
                admission_path=admissions["train"],
                m1_database=m1_database,
                split="train",
            )
            loader.assert_called_once()
            self.assertEqual(loader.call_args.kwargs["examples"], (example,))
            self.assertEqual(loader.call_args.kwargs["split"], "train")
            self.assertEqual(result_examples, (example,))
            self.assertIs(result_batch, batch)
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_joint_split_from_verified_admission(
                    graph=graph,
                    labels=(example.label,),
                    admission_path=admissions["validation"],
                    m1_database=m1_database,
                    train_admission_path=admissions["train"],
                    validation_admission_path=admissions["validation"],
                    test_admission_path=admissions["test"],
                    train_rights_receipts_path=rights["train"],
                    validation_rights_receipts_path=rights["validation"],
                    test_rights_receipts_path=rights["test"],
                    m1_resolver=resolver,
                    native_preflight_report=native_report,
                    max_seq_len=24,
                    split="train",
                )

    def test_joint_loader_binds_both_rights_purposes_and_exact_m2_m1_span(self):
        graph = make_graph()
        example = make_example("ex-1", "case-1", 1, ("season:spring",))
        validation_example = make_example(
            "ex-v1", "case-v1", 1, ("season:spring",),
            source_family="family", split="validation",
        )
        text_a, text_b = "乾元亨利貞", "坤元"
        raw_a, raw_b = text_a.encode("utf-8"), text_b.encode("utf-8")
        ref_a = SimpleNamespace(chunk_id="m1-chunk-a", byte_start=0, byte_end=len(raw_a))
        ref_b = SimpleNamespace(chunk_id="m1-chunk-b", byte_start=0, byte_end=len(raw_b))
        span_a = SimpleNamespace(
            evidence_ref=ref_a, byte_start=0, byte_end=len(raw_a),
            span_sha256=hashlib.sha256(raw_a).hexdigest(),
        )
        span_b = SimpleNamespace(
            evidence_ref=ref_b, byte_start=0, byte_end=len(raw_b),
            span_sha256=hashlib.sha256(raw_b).hexdigest(),
        )
        record = SimpleNamespace(
            split=SimpleNamespace(value="train"),
            evidence_refs=(ref_a, ref_b),
            gold_evidence_spans=(span_a, span_b),
        )
        validation_record = SimpleNamespace(
            split=SimpleNamespace(value="validation"),
            evidence_refs=(ref_a, ref_b),
            gold_evidence_spans=(span_a, span_b),
        )
        class Resolver:
            def resolve(self, reference):
                text = {"m1-chunk-a": text_a, "m1-chunk-b": text_b}[reference.chunk_id]
                return SimpleNamespace(reference=reference, text=text)

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            admissions = {}
            rights = {}
            for split in ("train", "validation", "test"):
                admissions[split] = root / f"{split}.jsonl"
                rights[split] = root / f"{split}-rights.json"
                example_id = {"train": "ex-1", "validation": "ex-v1", "test": "ex-test"}[split]
                admissions[split].write_text(
                    json.dumps({"example_id": example_id, "m2": {}}, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
                rights[split].write_text('{"receipts":[]}\n', encoding="utf-8")

            def preflight(**kwargs):
                return {
                    "required_use": kwargs["required_use"],
                    "admission_file_sha256": {
                        split: hashlib.sha256(admissions[split].read_bytes()).hexdigest()
                        for split in admissions
                    },
                    "rights_file_sha256": {
                        split: hashlib.sha256(rights[split].read_bytes()).hexdigest()
                        for split in rights
                    },
                }

            structure_report = preflight(
                required_use=STRUCTURE_USE,
                **{
                    "train_admission_path": admissions["train"],
                    "validation_admission_path": admissions["validation"],
                    "test_admission_path": admissions["test"],
                    "train_rights_receipts_path": rights["train"],
                    "validation_rights_receipts_path": rights["validation"],
                    "test_rights_receipts_path": rights["test"],
                },
            )
            native_report = {
                "schema_version": 1,
                "source_family_splits_disjoint": True,
                "group_splits_disjoint": True,
                "train_validation_test_graphs_disjoint": True,
                "rights_required_use": STRUCTURE_USE,
                "rights_admission_sha256": structure_report["admission_file_sha256"],
                "rights_receipt_sha256": structure_report["rights_file_sha256"],
            }
            with (
                patch("prototype.classiang_native_joint.run_training_rights_preflight", side_effect=preflight) as rights_gate,
                patch(
                    "prototype.classiang_native_joint._m2_record_from_json",
                    side_effect=(record, validation_record),
                ),
                patch(
                    "prototype.classiang_native_joint.verify_gold_evidence_spans",
                    return_value=SimpleNamespace(
                        record_sha256="a" * 64,
                        verification_sha256="b" * 64,
                        verified_span_count=2,
                    ),
                ),
            ):
                batch = load_verified_joint_text_batch(
                    graph=graph,
                    examples=(example,),
                    train_admission_path=admissions["train"],
                    validation_admission_path=admissions["validation"],
                    test_admission_path=admissions["test"],
                    train_rights_receipts_path=rights["train"],
                    validation_rights_receipts_path=rights["validation"],
                    test_rights_receipts_path=rights["test"],
                    m1_resolver=Resolver(),
                    native_preflight_report=native_report,
                    max_seq_len=24,
                )
                validation_batch = load_verified_joint_text_batch(
                    graph=graph,
                    examples=(validation_example,),
                    train_admission_path=admissions["train"],
                    validation_admission_path=admissions["validation"],
                    test_admission_path=admissions["test"],
                    train_rights_receipts_path=rights["train"],
                    validation_rights_receipts_path=rights["validation"],
                    test_rights_receipts_path=rights["test"],
                    m1_resolver=Resolver(),
                    native_preflight_report=native_report,
                    max_seq_len=24,
                    split="validation",
                )
            self.assertEqual(rights_gate.call_count, 4)
            self.assertEqual(
                {call.kwargs["required_use"] for call in rights_gate.call_args_list},
                {LANGUAGE_USE, STRUCTURE_USE},
            )
            self.assertEqual(batch.m1_chunk_ids, ("m1-chunk-a",))
            self.assertEqual(batch.span_sha256s, (span_a.span_sha256,))
            self.assertEqual(batch.required_uses, (LANGUAGE_USE, STRUCTURE_USE))
            self.assertEqual(batch.split, "train")
            self.assertEqual(validation_batch.split, "validation")
            self.assertEqual(validation_batch.example_ids, ("ex-v1",))

    def test_torch_structure_mirror_matches_existing_native_encoder_logits(self):
        graph = make_graph()
        example = make_example("ex-1", "case-1", 1, ("season:spring",))
        encoder = NativeStructureEncoder.initialize(
            graph, dimension=8, max_order=2, seed=13,
            context_values=("season:spring",),
        )
        mirror = TorchNativeStructureEncoder(encoder, output_dimension=8)
        features, _slots, _bases, coverage, _tokens = encoder._forward_features(
            graph, example.order.relation_ids, example.context,
        )
        expected = [
            encoder.output_bias[index]
            + sum(weight * value for weight, value in zip(encoder.output_weights[index], features))
            for index in range(3)
        ]
        actual = mirror(graph, (example,))
        for left, right in zip(actual["logits"][0].detach().tolist(), expected):
            self.assertAlmostEqual(left, right, places=5)
        self.assertAlmostEqual(
            float(actual["vocabulary_coverage"][0]), coverage, places=6,
        )


    def test_epoch_runner_selects_on_validation_tests_once_and_resumes_optimizer(self):
        torch.manual_seed(17)
        graphs = {
            "train": make_graph("family-train"),
            "validation": make_graph("family-validation"),
            "test": make_graph("family-test"),
        }
        contexts = (("season:spring",), ("season:autumn",))
        examples = {
            "train": (
                make_example("train-1", "train-case-1", 1, contexts[0],
                             source_family="family-train", split="train"),
                make_example("train-2", "train-case-2", 0, contexts[1],
                             source_family="family-train", split="train"),
            ),
            "validation": (
                make_example("validation-1", "validation-case-1", 1, contexts[0],
                             source_family="family-validation", split="validation"),
                make_example("validation-2", "validation-case-2", 0, contexts[1],
                             source_family="family-validation", split="validation"),
            ),
            "test": (
                make_example("test-1", "test-case-1", 1, contexts[0],
                             source_family="family-test", split="test"),
                make_example("test-2", "test-case-2", 0, contexts[1],
                             source_family="family-test", split="test"),
            ),
        }
        encoder = NativeStructureEncoder.initialize(
            graphs["train"], dimension=8, max_order=2, seed=19,
            context_values=("season:spring", "season:autumn"),
        )
        structure_model = TorchNativeStructureEncoder(encoder, output_dimension=8)
        language_model = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                vocab_size=259, d_model=8, n_layers=1, num_classiang_slots=2,
                max_seq_len=24, dropout=0.0,
            )
        )
        texts = {
            "train": ("乾元亨利貞", "坤元亨利貞"),
            "validation": ("屯蒙", "需訟"),
            "test": ("師比", "小畜"),
        }
        shared_native_digest = "c" * 64
        shared_rights_digest = "d" * 64

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = {}
            rights_paths = {}
            batches = {}
            for split in ("train", "validation", "test"):
                paths[split] = root / f"{split}.jsonl"
                rights_paths[split] = root / f"{split}-rights.json"
                paths[split].write_text(f"{split}-admission-snapshot", encoding="utf-8")
                rights_paths[split].write_text(f"{split}-rights-snapshot", encoding="utf-8")
                batches[split] = VerifiedJointTextBatch(
                    input_ids=collate_token_windows([
                        encode_utf8_bytes(text) for text in texts[split]
                    ]),
                    example_ids=tuple(row.label.example_id for row in examples[split]),
                    m1_chunk_ids=(f"{split}-m1-1", f"{split}-m1-2"),
                    span_sha256s=tuple(
                        hashlib.sha256(text.encode("utf-8")).hexdigest()
                        for text in texts[split]
                    ),
                    split=split,
                    admission_sha256=hashlib.sha256(paths[split].read_bytes()).hexdigest(),
                    rights_sha256=hashlib.sha256(rights_paths[split].read_bytes()).hexdigest(),
                    required_uses=(LANGUAGE_USE, STRUCTURE_USE),
                    native_preflight_sha256=shared_native_digest,
                    rights_preflight_sha256=shared_rights_digest,
                )

            optimizer = torch.optim.AdamW(
                list(language_model.parameters()) + list(structure_model.parameters()),
                lr=1e-3,
            )
            checkpoint = root / "joint-resume.pt"
            report = train_joint_epochs(
                language_model=language_model,
                structure_model=structure_model,
                train_graph=graphs["train"],
                validation_graph=graphs["validation"],
                test_graph=graphs["test"],
                train_examples=examples["train"],
                validation_examples=examples["validation"],
                test_examples=examples["test"],
                train_batch=batches["train"],
                validation_batch=batches["validation"],
                test_batch=batches["test"],
                optimizer=optimizer,
                train_admission_path=paths["train"],
                train_rights_receipts_path=rights_paths["train"],
                validation_admission_path=paths["validation"],
                validation_rights_receipts_path=rights_paths["validation"],
                test_admission_path=paths["test"],
                test_rights_receipts_path=rights_paths["test"],
                checkpoint_path=checkpoint,
                epochs=2,
                batch_size=2,
                seed=23,
                patience=2,
            )
            self.assertEqual(report["test_evaluation_count"], 1)
            self.assertTrue(report["locked_test_used_for_model_selection"] is False)
            self.assertTrue(report["test_report"]["locked_test_used"])
            self.assertTrue(report["optimizer_state_saved"])
            self.assertTrue(checkpoint.is_file())

            restored_language, restored_structure, restored_optimizer, payload = load_joint_checkpoint(
                path=checkpoint, graph=graphs["train"],
            )
            for key, value in language_model.state_dict().items():
                self.assertTrue(torch.equal(value, restored_language.state_dict()[key]), key)
            for key, value in structure_model.state_dict().items():
                self.assertTrue(torch.equal(value, restored_structure.state_dict()[key]), key)
            self.assertTrue(restored_optimizer.state_dict()["state"])
            self.assertEqual(payload["training_report"]["test_evaluation_count"], 1)

            # A production run leaves locked-test inputs out of the training
            # process and delegates that one evaluation to the sealed evaluator.
            no_test_checkpoint = root / "joint-train-only.pt"
            train_only_report = train_joint_epochs(
                language_model=restored_language,
                structure_model=restored_structure,
                train_graph=graphs["train"],
                validation_graph=graphs["validation"],
                train_examples=examples["train"],
                validation_examples=examples["validation"],
                train_batch=batches["train"],
                validation_batch=batches["validation"],
                optimizer=restored_optimizer,
                train_admission_path=paths["train"],
                train_rights_receipts_path=rights_paths["train"],
                validation_admission_path=paths["validation"],
                validation_rights_receipts_path=rights_paths["validation"],
                checkpoint_path=no_test_checkpoint,
                epochs=1,
                batch_size=2,
                seed=29,
                patience=1,
            )
            self.assertEqual(train_only_report["test_evaluation_count"], 0)
            self.assertIsNone(train_only_report["test_report"])
            self.assertTrue(train_only_report["test_deferred_to_isolated_evaluator"])
            train_only_payload = torch.load(no_test_checkpoint, map_location="cpu", weights_only=False)
            self.assertEqual(train_only_payload["training_report"]["test_evaluation_count"], 0)

            # The evaluator reconstructs the training vocabulary from the
            # checkpoint; it must not initialize it from the locked-test graph.
            restored_without_graph = load_joint_checkpoint(path=no_test_checkpoint)
            self.assertEqual(
                restored_without_graph[3]["model_type"],
                train_only_payload["model_type"],
            )

    def test_joint_graph_projection_is_bound_to_requested_split(self):
        graph = make_graph("family-validation")
        example = make_example(
            "validation-1", "validation-case-1", 1, ("season:spring",),
            source_family="family-validation", split="validation",
        )
        projected = project_graph_for_joint_split(
            graph, (example,), split="validation",
        )
        self.assertEqual(
            {row.source_family for row in projected.evidence},
            {"family-validation"},
        )
        self.assertEqual(
            {row.relation_id for row in projected.relations},
            {"r1", "r2"},
        )
        with self.assertRaisesRegex(ValueError, "another split"):
            project_graph_for_joint_split(graph, (example,), split="test")

    def test_joint_batch_rejects_non_train_split_and_missing_rights_purpose(self):
        graph = make_graph()
        examples = (
            make_example("ex-1", "case-1", 1, ("season:spring",)),
            make_example("ex-2", "case-2", 0, ("season:autumn",)),
        )
        input_ids = collate_token_windows([
            encode_utf8_bytes("乾元亨"), encode_utf8_bytes("坤元利"),
        ])
        common = dict(
            input_ids=input_ids, example_ids=("ex-1", "ex-2"),
            m1_chunk_ids=("e1", "e2"), span_sha256s=("a" * 64, "b" * 64),
            admission_sha256="c" * 64, rights_sha256="d" * 64,
            native_preflight_sha256="e" * 64,
            rights_preflight_sha256="f" * 64,
        )
        with self.assertRaisesRegex(ValueError, "train, validation, or test"):
            VerifiedJointTextBatch(
                **common, split="dev", required_uses=(LANGUAGE_USE, STRUCTURE_USE),
            ).validate(examples)
        with self.assertRaisesRegex(ValueError, "separate language and structural"):
            VerifiedJointTextBatch(
                **common, split="train", required_uses=(LANGUAGE_USE,),
            ).validate(examples)


if __name__ == "__main__":
    unittest.main()
