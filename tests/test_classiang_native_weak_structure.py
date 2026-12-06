"""Tests for weak-only training of the native differentiable structure encoder."""
import hashlib
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_parallel import WeakCompositionExample

STRUCTURE_TRAINING_USE = "classiang_native_graph_training"
LANGUAGE_TRAINING_USE = "native_language_model_training"

if torch is not None:
    from prototype.classiang_native_foundation import NativeStructureEncoder
    from prototype.classiang_native_joint import TorchNativeStructureEncoder
    from prototype.classiang_native_language import NativeClassiangLanguageModel, NativeLanguageConfig
    from prototype.classiang_native_weak_structure import (
        NativeClassiangWeakStructurePretrainer,
        NativeWeakStructureBatch,
        fit_native_classiang_weak_structure,
        predict_native_classiang_weak_structure_query,
    )
    from prototype.classiang_native_operator_model import NativeCompositionQuery


def fixture_graph():
    evidence = []
    symbols = []
    relations = []
    rows = []
    for index in range(6):
        family = f"synthetic:family-{index}"
        source = f"synthetic:source-{index}"
        locator = f"synthetic:book:{index}"
        e1, e2 = f"synthetic:e{index}-1", f"synthetic:e{index}-2"
        evidence.extend((
            EvidenceRef(e1, source, family, locator, "CC0-1.0", False),
            EvidenceRef(e2, source, family, locator, "CC0-1.0", False),
        ))
        sids = [f"s{index}-{position}" for position in range(4)]
        symbols.extend((
            Symbol(sids[0], "natural", "agent", (("kind", "active"),), (e1,)),
            Symbol(sids[1], "natural", "object", (("kind", "passive"),), (e1,)),
            Symbol(sids[2], "natural", "source", (("kind", "prior"),), (e2,)),
            Symbol(sids[3], "natural", "state", (("kind", "changed"),), (e2,)),
        ))
        r1, r2 = f"r{index}-1", f"r{index}-2"
        relations.extend((
            Relation(r1, "initiates", (("agent", sids[0]), ("patient", sids[1])), (e1,)),
            Relation(r2, "transforms", (("source", sids[2]), ("target", sids[3])), (e2,)),
        ))
        rows.append((index, family, source, locator, r1, r2, (e1, e2)))
    return SymbolGraph(tuple(evidence), tuple(symbols), tuple(relations)), rows


MANIFEST = hashlib.sha256(b"synthetic-only native weak-structure fixture manifest").hexdigest()
REPOSITORY = "synthetic://zhouyi-ai/native-weak-structure-fixture"
REVISION = "synthetic-fixture-revision-1"


def graph_for_rows(graph, rows):
    selected = {item for row in rows for item in row[6]}
    evidence = tuple(item for item in graph.evidence if item.evidence_id in selected)
    symbols = tuple(item for item in graph.symbols if set(item.evidence_ids).issubset(selected))
    symbol_ids = {item.symbol_id for item in symbols}
    relations = tuple(
        item for item in graph.relations
        if set(item.evidence_ids).issubset(selected)
        and all(symbol_id in symbol_ids for _role, symbol_id in item.roles)
    )
    return SymbolGraph(evidence, symbols, relations)


def weak_example(row):
    index, family, source, locator, r1, r2, evidence_ids = row
    return WeakCompositionExample(
        example_id=f"weak-{index}",
        relation_ids=(r1, r2),
        evidence_ids=evidence_ids,
        context=(),
        label=index % 2,
        confidence=0.7 + (index % 3) * 0.1,
        annotation_status="weak",
        source_id=source,
        source_locator=locator,
        source_family_id=family,
        group_id=f"group-{index}",
        generator_version="weak-rules-v2",
        source_repository=REPOSITORY,
        source_revision=REVISION,
        corpus_manifest_sha256=MANIFEST,
        license_id="CC0-1.0",
        training_permitted=True,
        attribution_required=False,
        share_alike_required=False,
    )


def batch(examples, split, allowed_uses=(STRUCTURE_TRAINING_USE, LANGUAGE_TRAINING_USE)):
    return NativeWeakStructureBatch(
        examples=tuple(examples),
        split=split,
        corpus_manifest_sha256=MANIFEST,
        source_repository=REPOSITORY,
        source_revision=REVISION,
        license_id="CC0-1.0",
        allowed_uses=tuple(allowed_uses),
        structure_authorization_ref=f"synthetic-test-only:structure-use:{MANIFEST}",
        language_authorization_ref=(
            f"synthetic-test-only:language-use:{MANIFEST}" if LANGUAGE_TRAINING_USE in allowed_uses else None
        ),
        attribution_required=False,
        share_alike_required=False,
    )


@unittest.skipUnless(torch is not None, "optional PyTorch model extra is not installed")
class NativeWeakStructurePretrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(311)
        full_graph, self.rows = fixture_graph()
        self.train_graph = graph_for_rows(full_graph, self.rows[:4])
        self.validation_graph = graph_for_rows(full_graph, self.rows[4:])
        base = NativeStructureEncoder.initialize(
            self.train_graph, dimension=4, max_order=3, seed=313,
        )
        self.structure = TorchNativeStructureEncoder(base, output_dimension=8)
        self.language = NativeClassiangLanguageModel(
            NativeLanguageConfig(
                vocab_size=259,
                d_model=8,
                n_layers=1,
                num_classiang_slots=3,
                max_seq_len=24,
                dropout=0.0,
            )
        )
        self.model = NativeClassiangWeakStructurePretrainer(
            self.language, self.structure,
        )
        self.train_batch = batch([weak_example(row) for row in self.rows[:4]], "train")
        self.validation_batch = batch([weak_example(row) for row in self.rows[4:]], "validation")

    def test_weak_training_updates_native_structure_parameters_but_freezes_language(self):
        structure_before = self.structure.token_embedding.weight.detach().clone()
        native_readout_before = self.structure.output_weights.detach().clone()
        language_before = {
            name: value.detach().clone()
            for name, value in self.language.state_dict().items()
        }
        report = fit_native_classiang_weak_structure(
            self.model, self.train_graph, self.validation_graph, self.train_batch, self.validation_batch,
            epochs=3, learning_rate=0.01, seed=317,
        )
        self.assertEqual(len(report["train_loss"]), 3)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in report["train_loss"]))
        self.assertNotEqual(
            self.structure.token_embedding.weight.detach().tolist(),
            structure_before.tolist(),
        )
        self.assertNotEqual(
            self.structure.output_weights.detach().tolist(),
            native_readout_before.tolist(),
        )
        for name, value in self.language.state_dict().items():
            self.assertTrue(torch.equal(value, language_before[name]), name)
        self.assertEqual(self.model.weak_trained_examples, 4)
        self.assertEqual(self.structure.base_encoder.trained_examples, 0)
        self.assertEqual(self.structure.base_encoder.epochs, 0)
        self.assertEqual(report["gold_status"], "not_gold")
        self.assertEqual(report["annotation_status"], "weak_only")
        self.assertFalse(self.model.training_provenance["language_workspace_updated"])
        self.assertEqual(self.model.training_provenance["structure_training_use"], STRUCTURE_TRAINING_USE)

    def test_query_uses_updated_native_structure_encoder_without_gold_promotion(self):
        fit_native_classiang_weak_structure(
            self.model, self.train_graph, self.validation_graph, self.train_batch, self.validation_batch,
            epochs=2, learning_rate=0.01, seed=331,
        )
        row = self.rows[5]
        result = predict_native_classiang_weak_structure_query(
            self.model, self.validation_graph, NativeCompositionQuery((row[5], row[4])),
        )
        self.assertIsNone(result["decision"])
        self.assertEqual(result["decision_status"], "hypothesis_only")
        self.assertEqual(result["ordered_relation_ids"], [row[5], row[4]])
        self.assertEqual(result["gold_status"], "not_gold")
        self.assertEqual(result["annotation_status"], "weak_only")
        self.assertGreaterEqual(result["confidence"], 1.0 / 3.0)

    def test_cc_by_sa_batches_must_preserve_license_obligations(self):
        bad_attribution = replace(
            self.train_batch,
            license_id="CC BY-SA 4.0",
            attribution_required=False,
            share_alike_required=True,
        )
        with self.assertRaisesRegex(ValueError, "CC BY-SA weak batches must preserve attribution and share-alike"):
            bad_attribution.validate(self.train_graph)
        bad_share_alike = replace(
            self.train_batch,
            license_id="CC-BY-SA-4.0",
            attribution_required=True,
            share_alike_required=False,
        )
        with self.assertRaisesRegex(ValueError, "CC BY-SA weak batches must preserve attribution and share-alike"):
            bad_share_alike.validate(self.train_graph)

    def test_weak_batches_require_distinct_source_use_authorization_refs(self):
        valid = self.train_batch
        invalid = replace(
            valid, language_authorization_ref=valid.structure_authorization_ref,
        )
        with self.assertRaisesRegex(ValueError, "separate authorization reference"):
            invalid.validate(self.train_graph)

    def test_updating_language_workspace_requires_separate_permission(self):
        denied = batch(
            self.train_batch.examples, "train", allowed_uses=(STRUCTURE_TRAINING_USE,),
        )
        denied_validation = batch(
            self.validation_batch.examples, "validation", allowed_uses=(STRUCTURE_TRAINING_USE,),
        )
        with self.assertRaisesRegex(ValueError, "separate native_language_model_training authorization"):
            fit_native_classiang_weak_structure(
                self.model, self.train_graph, self.validation_graph, denied, denied_validation,
                epochs=1, train_language_workspace=True,
            )

    def test_language_workspace_updates_only_with_both_explicit_purposes(self):
        language_before = {
            name: value.detach().clone()
            for name, value in self.language.state_dict().items()
        }
        report = fit_native_classiang_weak_structure(
            self.model, self.train_graph, self.validation_graph,
            self.train_batch, self.validation_batch,
            epochs=2, learning_rate=0.01, seed=337,
            train_language_workspace=True,
        )
        self.assertTrue(report["training_provenance"]["language_workspace_updated"])
        self.assertEqual(
            report["training_provenance"]["language_training_use"],
            LANGUAGE_TRAINING_USE,
        )
        self.assertTrue(any(
            not torch.equal(value, language_before[name])
            for name, value in self.language.state_dict().items()
        ))
        self.assertNotEqual(
            self.model.language_model_sha256_before,
            self.model.language_model_sha256_after,
        )

    def test_rejects_train_validation_source_family_leakage(self):
        leaked_rows = (self.rows[0], self.rows[4])
        leaked_validation = batch(
            (weak_example(self.rows[0]), weak_example(self.rows[4])),
            "validation",
        )
        full_graph, _rows = fixture_graph()
        leaked_graph = graph_for_rows(full_graph, leaked_rows)
        with self.assertRaisesRegex(ValueError, "source families must be disjoint"):
            fit_native_classiang_weak_structure(
                self.model, self.train_graph, leaked_graph,
                self.train_batch, leaked_validation, epochs=1,
            )

    def test_rejects_locked_test_and_missing_structure_use(self):
        locked = batch(self.validation_batch.examples, "locked_test")
        with self.assertRaisesRegex(ValueError, "train or validation"):
            locked.validate(self.validation_graph)
        no_structure = batch(
            self.train_batch.examples, "train", allowed_uses=(LANGUAGE_TRAINING_USE,),
        )
        with self.assertRaisesRegex(ValueError, "classiang_native_graph_training permission"):
            no_structure.validate(self.train_graph)

    def test_refuses_modified_torch_structure_weights_without_training_receipt(self):
        with torch.no_grad():
            self.structure.token_embedding.weight[0, 0].add_(0.5)
        with self.assertRaisesRegex(ValueError, "previously modified native structure encoder state"):
            fit_native_classiang_weak_structure(
                self.model, self.train_graph, self.validation_graph,
                self.train_batch, self.validation_batch, epochs=1,
            )

    def test_weak_checkpoint_roundtrip_preserves_native_weights_and_non_gold_status(self):
        fit_native_classiang_weak_structure(
            self.model, self.train_graph, self.validation_graph,
            self.train_batch, self.validation_batch,
            epochs=2, learning_rate=0.01, seed=347,
        )
        row = self.rows[5]
        query = NativeCompositionQuery((row[5], row[4]))
        expected = predict_native_classiang_weak_structure_query(
            self.model, self.validation_graph, query,
        )
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "weak-native.pt"
            digest = self.model.save_checkpoint(checkpoint)
            self.assertEqual(len(digest), 64)
            restored = NativeClassiangWeakStructurePretrainer.load_checkpoint(checkpoint)
            actual = predict_native_classiang_weak_structure_query(
                restored, self.validation_graph, query,
            )
            self.assertEqual(restored.weak_trained_examples, self.model.weak_trained_examples)
            self.assertEqual(restored.training_provenance, self.model.training_provenance)
            self.assertEqual(actual["gold_status"], "not_gold")
            self.assertEqual(actual["annotation_status"], "weak_only")
            self.assertEqual(actual["decision_status"], "hypothesis_only")
            self.assertEqual(actual["predicted_class"], expected["predicted_class"])
            for key, value in expected["probabilities"].items():
                self.assertAlmostEqual(actual["probabilities"][key], value, places=7)
            self.assertFalse(restored.language_workspace_trainable)
            self.assertTrue(all(not p.requires_grad for p in restored.language_model.parameters()))

    def test_checkpoint_refuses_untrained_or_gold_relabelled_weak_models(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "untrained"):
                self.model.save_checkpoint(Path(tmp) / "untrained.pt")
            fit_native_classiang_weak_structure(
                self.model, self.train_graph, self.validation_graph,
                self.train_batch, self.validation_batch, epochs=1,
            )
            checkpoint = Path(tmp) / "weak.pt"
            self.model.save_checkpoint(checkpoint)
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            payload["gold_status"] = "gold"
            tampered = Path(tmp) / "tampered.pt"
            torch.save(payload, tampered)
            with self.assertRaisesRegex(ValueError, "unsupported or non-weak"):
                NativeClassiangWeakStructurePretrainer.load_checkpoint(tampered)

    def test_weak_training_refuses_a_previously_gold_trained_structure_encoder(self):
        self.structure.base_encoder.trained_examples = 1
        with self.assertRaisesRegex(ValueError, "fresh native structure encoder"):
            fit_native_classiang_weak_structure(
                self.model, self.train_graph, self.validation_graph, self.train_batch, self.validation_batch, epochs=1,
            )


if __name__ == "__main__":
    unittest.main()
