import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_gold_evaluate import evaluate_locked_test
from prototype.classiang_gold_train import train_gold_from_manifest


def _record(index: int, source_id: str, group_id: str) -> dict:
    text = f"machine {index} transfers water through pipe"
    positive_start = text.index("transfers water")
    negative_start = text.index("pipe")
    return {
        "observation_id": f"obs-{index}",
        "subject_id": f"subject-{index}",
        "domain": "mechanical",
        "source_id": source_id,
        "group_id": group_id,
        "text": text,
        "annotations": [{
            "start_char": positive_start,
            "end_char": positive_start + len("transfers water"),
            "dimension": "function",
            "value": "transfers-water",
            "purposes": ["recognition"],
        }],
        "negative_annotations": [{
            "start_char": negative_start,
            "end_char": negative_start + len("pipe"),
        }],
    }


def _fixture(root: Path) -> Path:
    split_rows = {
        "train": [
            _record(0, "source-train", "train-group-a"),
            _record(1, "source-train", "train-group-b"),
        ],
        "dev": [_record(2, "source-dev", "dev-group")],
        "locked_test": [_record(3, "source-test", "test-group")],
    }
    source_texts = {}
    rows_by_source = {}
    for rows in split_rows.values():
        for row in rows:
            rows_by_source.setdefault(row["source_id"], []).append(row)
    for source_id, rows in rows_by_source.items():
        pieces = []
        offset = 0
        for index, row in enumerate(rows):
            if index:
                pieces.append(b"\n")
                offset += 1
            text_bytes = row["text"].encode("utf-8")
            row["source_start_byte"] = offset
            row["source_end_byte"] = offset + len(text_bytes)
            pieces.append(text_bytes)
            offset += len(text_bytes)
        source_texts[source_id] = b"".join(pieces)

    datasets = {}
    for split, rows in split_rows.items():
        raw = json.dumps(
            {"schema_version": 1, "examples": rows},
            ensure_ascii=False, sort_keys=True,
        ).encode("utf-8")
        filename = f"{split}.json"
        (root / filename).write_bytes(raw)
        datasets[split] = {
            "path": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    sources = []
    receipts = []
    for source_id, family_id, source_uri, split in (
        ("source-train", "family-train", "https://example.test/train", "train"),
        ("source-dev", "family-dev", "https://example.test/dev", "dev"),
        ("source-test", "family-test", "https://example.test/test", "locked_test"),
    ):
        source_object_path = f"source-objects/{source_id}.txt"
        source_object_bytes = source_texts[source_id]
        source_object_file = root / source_object_path
        source_object_file.parent.mkdir(parents=True, exist_ok=True)
        source_object_file.write_bytes(source_object_bytes)
        source = {
            "source_id": source_id,
            "source_family_id": family_id,
            "source_uri": source_uri,
            "license_id": "CC0-1.0",
            "source_object_path": source_object_path,
            "source_object_id": f"transcription-{source_id}",
            "source_content_sha256": hashlib.sha256(source_object_bytes).hexdigest(),
            "textual_layer": "received-base-text-only",
            "edition_or_witness_id": f"edition-{source_id}",
        }
        sources.append(source)
        receipts.append({
            "schema_version": 1,
            "receipt_id": f"rights-{source_id}",
            **source,
            "decision": "approved",
            "split_scope": split,
            "allowed_uses": ["classiang_text_span_training"],
            "rights_basis": "Test-only explicit source-object permission",
            "evidence_uris": [f"https://example.test/rights/{source_id}"],
            "reviewer_ids": ["ai:provider:model:reviewer-a", "ai:provider:model:reviewer-b"],
            "adjudicator_id": "ai:provider:model:adjudicator-c",
            "reviewed_at": "2026-11-28T00:00:00Z",
            "expires_at": None,
            "revoked_at": None,
            "noncommercial_only": False,
        })
    rights_path = root / "rights.jsonl"
    rights_raw = "".join(json.dumps(item, sort_keys=True) + "\n" for item in receipts).encode()
    rights_path.write_bytes(rights_raw)
    manifest = {
        "schema_version": 3,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v2",
        "sources": sources,
        "rights_receipts": {
            "path": "rights.jsonl",
            "sha256": hashlib.sha256(rights_raw).hexdigest(),
        },
        "groups": [
            {
                "group_id": "train-group-a", "source_id": "source-train",
                "split": "train", "annotation_status": "human_reviewed",
            },
            {
                "group_id": "train-group-b", "source_id": "source-train",
                "split": "train", "annotation_status": "human_reviewed",
            },
            {
                "group_id": "dev-group", "source_id": "source-dev",
                "split": "dev", "annotation_status": "human_reviewed",
            },
            {
                "group_id": "test-group", "source_id": "source-test",
                "split": "locked_test", "annotation_status": "human_reviewed",
            },
        ],
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return path


def _tiered_fixture(root: Path) -> Path:
    manifest_path = _fixture(root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 4
    manifest["tier_policy"] = "classiang-gold-tiers-v1"
    split_tiers = {
        "train": ("G1", ["ai:provider:model:reviewer-a"], None, False, False),
        "dev": ("G2", ["ai:provider:model:reviewer-a", "ai:provider:model:reviewer-b"], "ai:provider:model:adjudicator-c", True, False),
        "locked_test": ("G3", ["ai:provider:model:reviewer-a", "ai:provider:model:reviewer-b"], "ai:provider:model:adjudicator-c", True, True),
    }
    source_split = {}
    for group in manifest["groups"]:
        split = group["split"]
        tier, reviewer_ids, adjudicator_id, context_reviewed, witness_verified = split_tiers[split]
        group.update({
            "admission_tier": tier,
            "reviewer_ids": reviewer_ids,
            "adjudicator_id": adjudicator_id,
            "context_reviewed": context_reviewed,
            "witness_verified": witness_verified,
        })
        source_split[group["source_id"]] = split
    rights_path = root / "rights.jsonl"
    receipts = [json.loads(line) for line in rights_path.read_text(encoding="utf-8").splitlines()]
    for receipt in receipts:
        _, reviewer_ids, adjudicator_id, _, _ = split_tiers[source_split[receipt["source_id"]]]
        receipt["reviewer_ids"] = reviewer_ids
        receipt["adjudicator_id"] = adjudicator_id
    raw = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in receipts
    ).encode("utf-8")
    rights_path.write_bytes(raw)
    manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def _canonical_sha256(value):
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _ai_review_fixture(root: Path) -> Path:
    """Build an end-to-end schema-v5 training fixture with unchanged human rights approval."""
    manifest_path = _tiered_fixture(root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 5
    datasets_by_split = {
        split: json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
        for split in ("train", "dev", "locked_test")
    }
    source_by_id = {row["source_id"]: row for row in manifest["sources"]}
    for group in manifest["groups"]:
        group_id = group["group_id"]
        source_id = group["source_id"]
        split = group["split"]
        tier = group["admission_tier"]
        review_input = {
            "group_id": group_id,
            "source_id": source_id,
            "split": split,
            "source_content_sha256": source_by_id[source_id]["source_content_sha256"],
            "examples": [
                row for row in datasets_by_split[split]["examples"]
                if row["group_id"] == group_id
            ],
        }
        input_digest = _canonical_sha256(review_input)
        reviewer_count = 1 if tier == "G1" else 2
        attestations = []
        primary_digests = []
        for index in range(reviewer_count):
            result = {
                "decision": "accept",
                "claim": f"AI reviewed {group_id}.",
                "text_layer": "received-base-text-only",
                "shared_basis": ["exact-source-span"],
                "non_shared_basis": [],
                "scope_conditions": [],
                "required_invariants": ["UTF-8-byte-span-match"],
                "known_counterexamples": [],
                "causal_status": "unknown",
                "evidence_refs": [f"source:{source_id}"],
                "rationale": "The bounded label matches the exact, pinned source-text span.",
            }
            result_digest = _canonical_sha256(result)
            primary_digests.append(result_digest)
            attestations.append({
                "role": "independent_reviewer",
                "reviewer_id": f"ai-{split}-reviewer-{index + 1}",
                "provider": "test-provider",
                "model_id": f"test-model-{index + 1}",
                "model_version": "v1",
                "invocation_id": f"ai-invoke-{split}-review-{index + 1}",
                "prompt_sha256": hashlib.sha256(b"review-prompt").hexdigest(),
                "input_sha256": input_digest,
                "output_sha256": result_digest,
                "reviewed_at": "2026-12-01T06:00:00Z",
                "prior_reviews_visible": False,
                "result": result,
            })
        if tier != "G1":
            result = {
                "decision": "accept",
                "claim": f"AI adjudicated {group_id}.",
                "text_layer": "received-base-text-only",
                "relation_families": ["functional"],
                "shared_basis": ["exact-source-span"],
                "non_shared_basis": [],
                "scope_conditions": [],
                "required_invariants": ["UTF-8-byte-span-match"],
                "known_counterexamples": [],
                "causal_status": "unknown",
                "evidence_refs": [f"source:{source_id}", "ai-review-results"],
                "rationale": "The adjudicator compared both blind AI reviews with the source-bound input.",
                "ordered_relation_ids": [],
                "order_evidence_refs": [],
                "annotation_schema_version": 1,
            }
            adjudication_input = _canonical_sha256({
                "review_input_sha256": input_digest,
                "primary_review_output_sha256s": primary_digests,
            })
            attestations.append({
                "role": "adjudicator",
                "reviewer_id": f"ai-{split}-adjudicator",
                "provider": "test-provider",
                "model_id": "test-adjudicator-model",
                "model_version": "v1",
                "invocation_id": f"ai-invoke-{split}-adjudication",
                "prompt_sha256": hashlib.sha256(b"adjudication-prompt").hexdigest(),
                "input_sha256": adjudication_input,
                "output_sha256": _canonical_sha256(result),
                "reviewed_at": "2026-12-01T06:05:00Z",
                "prior_reviews_visible": True,
                "result": result,
            })
        group["annotation_status"] = "ai_reviewed"
        group["ai_review_attestations"] = attestations
        group.pop("reviewer_ids")
        group.pop("adjudicator_id")

    # AI source-use authorization stays in a separate source-rights receipt.
    rights_path = root / "rights.jsonl"
    receipts = [
        json.loads(line)
        for line in rights_path.read_text(encoding="utf-8").splitlines()
    ]
    for receipt in receipts:
        source_id = receipt["source_id"]
        if source_id == "source-train":
            receipt["reviewer_ids"] = ["ai:provider:model:rights-reviewer-a"]
            receipt["adjudicator_id"] = None
        else:
            receipt["reviewer_ids"] = ["ai:provider:model:rights-reviewer-a", "ai:provider:model:rights-reviewer-b"]
            receipt["adjudicator_id"] = "ai:provider:model:rights-adjudicator-c"
    raw = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n"
        for row in receipts
    ).encode("utf-8")
    rights_path.write_bytes(raw)
    manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest_path


class ClassiangGoldTrainingTests(unittest.TestCase):
    def test_trainer_uses_train_dev_then_separate_sealed_locked_test_evaluator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            checkpoint = root / "model.json"
            report_path = root / "report.json"
            report = train_gold_from_manifest(
                manifest, checkpoint_path=checkpoint, report_path=report_path,
            )
            self.assertTrue(checkpoint.exists())
            self.assertTrue(report_path.exists())
            self.assertEqual(report["training_tier"], "gold")
            self.assertEqual(report["trainer_loaded_splits"], ["train", "dev"])
            self.assertEqual(report["train_records"], 2)
            self.assertEqual(report["dev_records"], 1)
            self.assertEqual(report["locked_test_evaluator"]["split"], "locked_test")
            self.assertTrue(
                report["locked_test_evaluator"]["checkpoint_sealed_before_test_load"]
            )
            self.assertFalse(report["locked_test_evaluator"]["model_parameters_updated"])
            self.assertEqual(
                report["locked_test_evaluator"]["checkpoint_sha256"],
                report["checkpoint_sha256"],
            )
            self.assertEqual(
                report["checkpoint_sha256"],
                hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            )
            self.assertEqual(
                report["locked_test_evaluator"]["metrics"]["evaluated_records"], 1,
            )


    def test_tiered_g1_training_and_g3_locked_test_are_reported_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = train_gold_from_manifest(
                _tiered_fixture(root),
                checkpoint_path=root / "tiered-model.json",
                report_path=root / "tiered-report.json",
            )
        self.assertEqual(report["training_tier"], "G1")
        self.assertEqual(report["tier_policy"], "classiang-gold-tiers-v1")
        self.assertEqual(report["groups_by_tier"], {"G1": 2, "G2": 1, "G3": 1})
        self.assertTrue(report["benchmark_eligible"])
        self.assertEqual(report["locked_test_evaluation_grade"], "benchmark")
        self.assertEqual(
            report["locked_test_evaluator"]["locked_test_evaluation_grade"],
            "benchmark",
        )
        self.assertEqual(
            report["locked_test_evaluator"]["tier_policy"],
            "classiang-gold-tiers-v1",
        )


    def test_ai_reviewed_v5_trains_and_keeps_human_rights_receipt_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report = train_gold_from_manifest(
                _ai_review_fixture(root),
                checkpoint_path=root / "ai-reviewed-model.json",
                report_path=root / "ai-reviewed-report.json",
            )
        self.assertEqual(report["content_review_mode"], "ai")
        self.assertEqual(report["training_tier"], "G1")
        self.assertEqual(report["groups_by_tier"], {"G1": 2, "G2": 1, "G3": 1})
        self.assertTrue(report["benchmark_eligible"])
        self.assertEqual(report["locked_test_evaluator"]["content_review_mode"], "ai")
        self.assertEqual(
            report["locked_test_evaluator"]["locked_test_evaluation_grade"],
            "benchmark",
        )
        self.assertEqual(len(report["rights_receipt_ids"]), 3)
        self.assertEqual(
            report["locked_test_evaluator"]["rights_receipt_ids"],
            report["rights_receipt_ids"],
        )

    def test_invalid_manifest_blocks_before_checkpoint_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["sources"][2]["source_family_id"] = "family-train"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            checkpoint = root / "should-not-exist.json"
            with self.assertRaisesRegex(ValueError, "admission gate rejected"):
                train_gold_from_manifest(
                    manifest_path, checkpoint_path=checkpoint,
                    report_path=root / "report.json",
                )
            self.assertFalse(checkpoint.exists())

    def test_locked_evaluator_rejects_mutated_source_transcription(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            report = train_gold_from_manifest(
                manifest, checkpoint_path=root / "model.json",
                report_path=root / "report.json",
            )
            (root / "source-objects" / "source-test.txt").write_text(
                "changed locked-test transcription", encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "object content digest mismatch"):
                evaluate_locked_test(
                    dataset_path=root / "locked_test.json",
                    checkpoint_path=root / "model.json",
                    manifest_path=manifest,
                    rights_receipts_path=root / "rights.jsonl",
                    expected_manifest_sha256=report["manifest_sha256"],
                    expected_rights_receipts_sha256=report["rights_receipts_sha256"],
                    expected_dataset_sha256=report["dataset_sha256"]["locked_test"],
                    expected_checkpoint_sha256=report["checkpoint_sha256"],
                )

    def test_locked_evaluator_rejects_mutated_rights_receipt_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            report = train_gold_from_manifest(
                manifest, checkpoint_path=root / "model.json",
                report_path=root / "report.json",
            )
            with (root / "rights.jsonl").open("ab") as handle:
                handle.write(b" ")
            with self.assertRaisesRegex(ValueError, "receipt file SHA-256 mismatch"):
                evaluate_locked_test(
                    dataset_path=root / "locked_test.json",
                    checkpoint_path=root / "model.json",
                    manifest_path=manifest,
                    rights_receipts_path=root / "rights.jsonl",
                    expected_manifest_sha256=report["manifest_sha256"],
                    expected_rights_receipts_sha256=report["rights_receipts_sha256"],
                    expected_dataset_sha256=report["dataset_sha256"]["locked_test"],
                    expected_checkpoint_sha256=report["checkpoint_sha256"],
                )

    def test_locked_evaluator_rejects_changed_or_unsealed_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = _fixture(root)
            report = train_gold_from_manifest(
                manifest, checkpoint_path=root / "model.json",
                report_path=root / "report.json",
            )
            test_path = root / "locked_test.json"
            with self.assertRaisesRegex(ValueError, "checkpoint changed"):
                evaluate_locked_test(
                    dataset_path=test_path,
                    checkpoint_path=root / "model.json",
                    manifest_path=manifest,
                    rights_receipts_path=root / "rights.jsonl",
                    expected_manifest_sha256=report["manifest_sha256"],
                    expected_rights_receipts_sha256=report["rights_receipts_sha256"],
                    expected_dataset_sha256=report["dataset_sha256"]["locked_test"],
                    expected_checkpoint_sha256="0" * 64,
                )


if __name__ == "__main__":
    unittest.main()
