import hashlib
import tempfile
import unittest
from pathlib import Path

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
        save_joint_checkpoint,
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

def make_graph():
    evidence = (
        EvidenceRef("e1", "source", "family", "p.1", "CC-BY-4.0", True),
        EvidenceRef("e2", "source", "family", "p.2", "CC-BY-4.0", True),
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


def make_example(example_id, group_id, label, context):
    item = CompositionLabel(
        example_id=example_id, group_id=group_id, source_family="family",
        relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
        label=label, reviewed=True, label_basis="human_reviewed_pair",
        reviewer_id="reviewer", adjudication_id="adjudicator",
        scope="explicit-mechanism-order", conditions=("unconditional",),
        annotation_schema_version=2, composition_order=("r1", "r2"),
        composition_order_evidence_ids=("e1", "e2"),
    )
    receipt = NativeGoldAdmissionReceipt(
        example_id=example_id, case_id=group_id, split="train",
        source_lineage=("work", "edition", "witness"),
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
        with self.assertRaisesRegex(ValueError, "train split"):
            VerifiedJointTextBatch(
                **common, split="dev", required_uses=(LANGUAGE_USE, STRUCTURE_USE),
            ).validate(examples)
        with self.assertRaisesRegex(ValueError, "separate language and structural"):
            VerifiedJointTextBatch(
                **common, split="train", required_uses=(LANGUAGE_USE,),
            ).validate(examples)


if __name__ == "__main__":
    unittest.main()
