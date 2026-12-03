import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_dataset_manifest import validate_manifest


def _record(index: int, source_id: str, group_id: str) -> dict:
    text = f"engine {index} transfers water through pipe"
    start = text.index("transfers water")
    negative_start = text.index("pipe")
    return {
        "observation_id": f"obs-{index}",
        "subject_id": f"subject-{index}",
        "domain": "mechanical",
        "source_id": source_id,
        "group_id": group_id,
        "text": text,
        "annotations": [{
            "start_char": start,
            "end_char": start + len("transfers water"),
            "dimension": "function",
            "value": "transfers-water",
            "purposes": ["recognition"],
        }],
        "negative_annotations": [{
            "start_char": negative_start,
            "end_char": negative_start + len("pipe"),
        }],
    }


def _write_fixture(
    root: Path, *, leak_family: bool = False, reviewed: bool = True,
) -> Path:
    split_names = ("train", "dev", "locked_test")
    sources = []
    receipts = []
    groups = []
    datasets = {}
    for index, split in enumerate(split_names):
        source_id = f"source-{index}"
        group_id = f"group-{index}"
        family_id = (
            "shared-family" if leak_family and index in (0, 1)
            else f"family-{index}"
        )
        record = _record(index, source_id, group_id)
        source_object_bytes = record["text"].encode("utf-8")
        record["source_start_byte"] = 0
        record["source_end_byte"] = len(source_object_bytes)
        payload = {"schema_version": 1, "examples": [record]}
        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        filename = f"{split}.json"
        (root / filename).write_bytes(raw)
        datasets[split] = {
            "path": filename,
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
        source_object_path = f"source-objects/{source_id}.txt"
        source_object_file = root / source_object_path
        source_object_file.parent.mkdir(parents=True, exist_ok=True)
        source_object_file.write_bytes(source_object_bytes)
        source = {
            "source_id": source_id,
            "source_family_id": family_id,
            "source_uri": f"https://example.test/source/{index}",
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
        groups.append({
            "group_id": group_id,
            "source_id": source_id,
            "split": split,
            "annotation_status": (
                "pending" if not reviewed and split == "locked_test"
                else "human_reviewed"
            ),
        })
    rights_raw = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
        for item in receipts
    ).encode("utf-8")
    (root / "rights.jsonl").write_bytes(rights_raw)
    manifest = {
        "schema_version": 3,
        "datasets": datasets,
        "split_policy": "source_family_disjoint_v2",
        "sources": sources,
        "rights_receipts": {
            "path": "rights.jsonl",
            "sha256": hashlib.sha256(rights_raw).hexdigest(),
        },
        "groups": groups,
    }
    path = root / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return path


def _write_tiered_fixture(root: Path) -> Path:
    """Create a v4 fixture exercising one-review G1 and stepped-up G2/G3."""
    manifest_path = _write_fixture(root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 4
    manifest["tier_policy"] = "classiang-gold-tiers-v1"
    tiers = {
        "train": ("G1", ["ai:provider:model:reviewer-a"], None, False, False),
        "dev": ("G2", ["ai:provider:model:reviewer-a", "ai:provider:model:reviewer-b"], "ai:provider:model:adjudicator-c", True, False),
        "locked_test": ("G3", ["ai:provider:model:reviewer-a", "ai:provider:model:reviewer-b"], "ai:provider:model:adjudicator-c", True, True),
    }
    split_by_source = {}
    for group in manifest["groups"]:
        split = group["split"]
        tier, reviewers, adjudicator, context_reviewed, witness_verified = tiers[split]
        group.update({
            "admission_tier": tier,
            "reviewer_ids": reviewers,
            "adjudicator_id": adjudicator,
            "context_reviewed": context_reviewed,
            "witness_verified": witness_verified,
        })
        split_by_source[group["source_id"]] = split
    rights_path = root / "rights.jsonl"
    receipts = [json.loads(line) for line in rights_path.read_text(encoding="utf-8").splitlines()]
    for receipt in receipts:
        split = split_by_source[receipt["source_id"]]
        _, reviewers, adjudicator, _, _ = tiers[split]
        receipt["reviewer_ids"] = reviewers
        receipt["adjudicator_id"] = adjudicator
    rights_raw = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
        for item in receipts
    ).encode("utf-8")
    rights_path.write_bytes(rights_raw)
    manifest["rights_receipts"]["sha256"] = hashlib.sha256(rights_raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest_path


def _canonical_sha256(value):
    raw = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _write_ai_review_fixture(root: Path) -> Path:
    """Create v5 with AI content attestations and unchanged human rights receipts."""
    manifest_path = _write_fixture(root)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["schema_version"] = 5
    manifest["tier_policy"] = "classiang-gold-tiers-v1"
    tiers = {
        "train": ("G1", False, False, 1),
        "dev": ("G2", True, False, 2),
        "locked_test": ("G3", True, True, 2),
    }
    datasets_by_split = {
        split: json.loads((root / f"{split}.json").read_text(encoding="utf-8"))
        for split in ("train", "dev", "locked_test")
    }
    source_by_id = {row["source_id"]: row for row in manifest["sources"]}
    split_by_source = {}
    for group in manifest["groups"]:
        split = group["split"]
        tier, context_reviewed, witness_verified, reviewer_count = tiers[split]
        group_id = group["group_id"]
        source_id = group["source_id"]
        split_by_source[source_id] = split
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
        attestations = []
        primary_digests = []
        for index in range(reviewer_count):
            result = {
                "decision": "accept",
                "claim": f"AI reviewed source-backed example {group_id}.",
                "text_layer": "received-base-text-only",
                "shared_basis": ["source-backed-text-span"],
                "non_shared_basis": [],
                "scope_conditions": [],
                "required_invariants": ["exact-source-byte-span"],
                "known_counterexamples": [],
                "causal_status": "unknown",
                "evidence_refs": [f"m1:{source_id}"],
                "rationale": "AI review confirms the bounded annotation against the bound source span.",
            }
            output_digest = _canonical_sha256(result)
            primary_digests.append(output_digest)
            attestations.append({
                "role": "independent_reviewer",
                "reviewer_id": f"ai-reviewer-{split}-{index + 1}",
                "provider": "test-provider",
                "model_id": f"test-model-{index + 1}",
                "model_version": "v1",
                "invocation_id": f"invoke-review-{split}-{index + 1}",
                "prompt_sha256": hashlib.sha256(b"review-prompt").hexdigest(),
                "input_sha256": input_digest,
                "output_sha256": output_digest,
                "reviewed_at": "2026-12-01T06:00:00Z",
                "prior_reviews_visible": False,
                "result": result,
            })
        if tier != "G1":
            adjudication_result = {
                "decision": "accept",
                "claim": f"AI adjudicated source-backed example {group_id}.",
                "text_layer": "received-base-text-only",
                "shared_basis": ["source-backed-text-span"],
                "non_shared_basis": [],
                "scope_conditions": [],
                "required_invariants": ["exact-source-byte-span"],
                "known_counterexamples": [],
                "causal_status": "unknown",
                "evidence_refs": [f"m1:{source_id}", "ai-review-results"],
                "rationale": "AI adjudication compared both blind reviews and the pinned source evidence.",
                "relation_families": ["structural"],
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
                "reviewer_id": f"ai-adjudicator-{split}",
                "provider": "test-provider",
                "model_id": "test-adjudicator-model",
                "model_version": "v1",
                "invocation_id": f"invoke-adjudicate-{split}",
                "prompt_sha256": hashlib.sha256(b"adjudication-prompt").hexdigest(),
                "input_sha256": adjudication_input,
                "output_sha256": _canonical_sha256(adjudication_result),
                "reviewed_at": "2026-12-01T06:05:00Z",
                "prior_reviews_visible": True,
                "result": adjudication_result,
            })
        group.clear()
        group.update({
            "group_id": group_id,
            "source_id": source_id,
            "split": split,
            "annotation_status": "ai_reviewed",
            "admission_tier": tier,
            "context_reviewed": context_reviewed,
            "witness_verified": witness_verified,
            "ai_review_attestations": attestations,
        })

    # Keep legal/rightsholder review separate from the AI content attestations.
    rights_path = root / "rights.jsonl"
    receipts = [
        json.loads(line)
        for line in rights_path.read_text(encoding="utf-8").splitlines()
    ]
    for receipt in receipts:
        split = split_by_source[receipt["source_id"]]
        if split == "train":
            receipt["reviewer_ids"] = ["ai:provider:model:rights-reviewer-a"]
            receipt["adjudicator_id"] = None
        else:
            receipt["reviewer_ids"] = ["ai:provider:model:rights-reviewer-a", "ai:provider:model:rights-reviewer-b"]
            receipt["adjudicator_id"] = "ai:provider:model:rights-adjudicator-c"
    rights_raw = "".join(
        json.dumps(item, ensure_ascii=False, sort_keys=True) + "\n"
        for item in receipts
    ).encode("utf-8")
    rights_path.write_bytes(rights_raw)
    manifest["rights_receipts"]["sha256"] = hashlib.sha256(rights_raw).hexdigest()
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest_path


class ClassiangDatasetManifestTests(unittest.TestCase):
    def test_valid_manifest_reports_physically_disjoint_reviewed_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            report = validate_manifest(_write_fixture(Path(directory)))
        self.assertEqual(report["schema_version"], 3)
        self.assertEqual(report["records_by_split"], {
            "train": 1, "dev": 1, "locked_test": 1,
        })
        self.assertEqual(report["groups_by_split"], {
            "train": 1, "dev": 1, "locked_test": 1,
        })
        self.assertTrue(report["source_family_disjoint"])
        self.assertTrue(report["split_files_disjoint"])
        self.assertTrue(report["all_groups_human_reviewed"])
        self.assertEqual(set(report["datasets"]), {"train", "dev", "locked_test"})

    def test_accepts_tiered_v4_manifest_with_single_review_g1(self):
        with tempfile.TemporaryDirectory() as directory:
            report = validate_manifest(_write_tiered_fixture(Path(directory)))
        self.assertEqual(report["schema_version"], 4)
        self.assertEqual(report["groups_by_tier"], {"G1": 1, "G2": 1, "G3": 1})
        self.assertEqual(report["minimum_training_tier"], "G1")
        self.assertEqual(report["locked_test_evaluation_grade"], "benchmark")
        self.assertTrue(report["benchmark_eligible"])

    def test_locked_test_below_g3_is_exploratory_not_benchmark(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = _write_tiered_fixture(root)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][2]["admission_tier"] = "G2"
            manifest["groups"][2]["witness_verified"] = False
            path.write_text(json.dumps(manifest), encoding="utf-8")
            report = validate_manifest(path)
        self.assertFalse(report["benchmark_eligible"])
        self.assertEqual(report["locked_test_evaluation_grade"], "exploratory_only")

    def test_rejects_g2_without_full_context_review(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = _write_tiered_fixture(root)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][1]["context_reviewed"] = False
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires full-context review"):
                validate_manifest(path)

    def test_rejects_g3_without_source_witness_verification(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = _write_tiered_fixture(root)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][2]["witness_verified"] = False
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires source-witness verification"):
                validate_manifest(path)

    def test_rejects_g1_with_two_reviewers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = _write_tiered_fixture(root)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][0]["reviewer_ids"] = ["reviewer-a", "reviewer-b"]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "G1 requires one reviewer"):
                validate_manifest(path)


    def test_accepts_ai_reviewed_v5_with_separate_human_rights_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            report = validate_manifest(_write_ai_review_fixture(Path(directory)))
        self.assertEqual(report["schema_version"], 5)
        self.assertEqual(report["content_review_mode"], "ai")
        self.assertEqual(report["groups_by_tier"], {"G1": 1, "G2": 1, "G3": 1})
        self.assertTrue(report["all_groups_ai_reviewed"])
        self.assertFalse(report["all_groups_human_reviewed"])
        self.assertEqual(report["minimum_training_tier"], "G1")
        self.assertTrue(report["benchmark_eligible"])
        self.assertTrue(report["all_sources_rights_receipts_verified"])

    def test_v5_rejects_human_review_status(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_ai_review_fixture(Path(directory))
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][0]["annotation_status"] = "human_reviewed"
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "is not ai_reviewed"):
                validate_manifest(path)

    def test_v5_rejects_ai_review_output_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_ai_review_fixture(Path(directory))
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][0]["ai_review_attestations"][0]["output_sha256"] = "f" * 64
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match its structured result"):
                validate_manifest(path)

    def test_v5_rejects_primary_ai_review_that_can_see_other_review(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_ai_review_fixture(Path(directory))
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][1]["ai_review_attestations"][0]["prior_reviews_visible"] = True
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "primary AI reviews must be blind"):
                validate_manifest(path)

    def test_v5_binds_ai_review_input_to_exact_source_and_group_examples(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = _write_ai_review_fixture(root)
            train_path = root / "train.json"
            payload = json.loads(train_path.read_text(encoding="utf-8"))
            payload["examples"][0]["subject_id"] = "substituted-subject"
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            train_path.write_bytes(raw)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["datasets"]["train"]["sha256"] = hashlib.sha256(raw).hexdigest()
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "input digest does not bind"):
                validate_manifest(path)

    def test_v5_requires_distinct_ai_invocations_and_a_separate_adjudicator(self):
        with tempfile.TemporaryDirectory() as directory:
            path = _write_ai_review_fixture(Path(directory))
            manifest = json.loads(path.read_text(encoding="utf-8"))
            rows = manifest["groups"][1]["ai_review_attestations"]
            rows[1]["invocation_id"] = rows[0]["invocation_id"]
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "distinct invocations"):
                validate_manifest(path)

    def test_v5_preserves_g3_witness_and_g2_context_requirements(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = _write_ai_review_fixture(root)
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["groups"][2]["witness_verified"] = False
            path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "requires source-witness verification"):
                validate_manifest(path)

    def test_rejects_legacy_v2_boolean_only_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["schema_version"] = 2
            manifest.pop("rights_receipts")
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unsupported manifest schema_version"):
                validate_manifest(manifest_path)

    def test_rejects_example_text_not_matching_source_byte_span(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            train_path = root / "train.json"
            payload = json.loads(train_path.read_text(encoding="utf-8"))
            payload["examples"][0]["text"] = "fabricated text not in the source object"
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            train_path.write_bytes(raw)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["train"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "does not match its exact source-object byte span"):
                validate_manifest(manifest_path)

    def test_rejects_missing_source_byte_span(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            train_path = root / "train.json"
            payload = json.loads(train_path.read_text(encoding="utf-8"))
            payload["examples"][0].pop("source_start_byte")
            raw = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
            train_path.write_bytes(raw)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["train"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "valid UTF-8 source byte span"):
                validate_manifest(manifest_path)

    def test_rejects_source_object_content_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            (root / "source-objects" / "source-0.txt").write_text(
                "altered source text", encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "object content digest mismatch"):
                validate_manifest(manifest_path)

    def test_rejects_receipt_bound_to_a_different_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            rights_path = root / "rights.jsonl"
            rows = [json.loads(line) for line in rights_path.read_text().splitlines()]
            rows[0]["split_scope"] = "dev"
            raw = "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows).encode()
            rights_path.write_bytes(raw)
            manifest["rights_receipts"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not required split train"):
                validate_manifest(manifest_path)

    def test_rejects_source_family_leakage(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "source-family leakage"):
                validate_manifest(_write_fixture(Path(directory), leak_family=True))

    def test_rejects_unreviewed_locked_test_group(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "not human_reviewed"):
                validate_manifest(_write_fixture(Path(directory), reviewed=False))

    def test_rejects_locked_test_dataset_digest_mismatch(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest_path = _write_fixture(Path(directory))
            locked_path = Path(directory) / "locked_test.json"
            locked_path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "locked_test SHA-256 mismatch"):
                validate_manifest(manifest_path)

    def test_rejects_implicit_group_id(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            train_path = root / "train.json"
            payload = json.loads(train_path.read_text(encoding="utf-8"))
            payload["examples"][0].pop("group_id")
            raw = json.dumps(payload, sort_keys=True).encode("utf-8")
            train_path.write_bytes(raw)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["train"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "group_id explicitly"):
                validate_manifest(manifest_path)

    def test_rejects_unknown_source_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["groups"][0]["source_id"] = "missing-source"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unknown source_id"):
                validate_manifest(manifest_path)

    def test_rejects_group_placed_in_the_wrong_split_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            train_payload = json.loads((root / "train.json").read_text(encoding="utf-8"))
            row = train_payload["examples"][0]
            dev_payload = {"schema_version": 1, "examples": [row]}
            raw = json.dumps(dev_payload, sort_keys=True).encode("utf-8")
            (root / "dev.json").write_bytes(raw)
            manifest["datasets"]["dev"]["sha256"] = hashlib.sha256(raw).hexdigest()
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "assigned to train, not dev"):
                validate_manifest(manifest_path)

    def test_rejects_shared_file_for_multiple_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["dev"] = dict(manifest["datasets"]["train"])
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "separate dataset files"):
                validate_manifest(manifest_path)

    def test_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest_path = _write_fixture(root)
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            manifest["datasets"]["locked_test"]["path"] = "../locked.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "safe relative path"):
                validate_manifest(manifest_path)


if __name__ == "__main__":
    unittest.main()
