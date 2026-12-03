import hashlib
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path

from prototype.classiang_source_rights import (
    TEXT_SPAN_TRAINING, validate_source_receipts,
)


def _fixture(root: Path, **changes):
    source_bytes = b"verified diplomatic transcription bytes"
    source_path = root / "source.txt"
    source_path.write_bytes(source_bytes)
    source = {
        "source_id": "source-a",
        "source_family_id": "family-a",
        "source_uri": "https://example.test/catalog/source-a",
        "source_object_path": "source.txt",
        "source_object_id": "transcription-a",
        "source_content_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "textual_layer": "diplomatic-transcription",
        "edition_or_witness_id": "witness-a",
        "license_id": "CC0-1.0",
    }
    receipt = {
        "schema_version": 1,
        "receipt_id": "receipt-a",
        **source,
        "decision": "approved",
        "split_scope": "train",
        "allowed_uses": [TEXT_SPAN_TRAINING],
        "rights_basis": "Explicit test fixture permission",
        "evidence_uris": ["https://example.test/rights/source-a"],
        "reviewer_ids": ["ai:provider:model:reviewer-a", "ai:provider:model:reviewer-b"],
        "adjudicator_id": "ai:provider:model:adjudicator-c",
        "reviewed_at": "2026-11-28T00:00:00Z",
        "expires_at": None,
        "revoked_at": None,
        "noncommercial_only": False,
    }
    receipt.update(changes)
    rights_path = root / "rights.jsonl"
    raw = (json.dumps(receipt, sort_keys=True) + "\n").encode()
    rights_path.write_bytes(raw)
    return source, rights_path, hashlib.sha256(raw).hexdigest()


class ClassiangSourceRightsTests(unittest.TestCase):
    def test_accepts_exact_source_object_and_requested_purpose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(root)
            report = validate_source_receipts(
                sources=[source], receipts_path=rights_path,
                expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                base_dir=root,
                now=datetime(2026, 11, 29, tzinfo=timezone.utc),
            )
        self.assertEqual(report["source_ids"], ["source-a"])
        self.assertEqual(report["receipt_ids"], ["receipt-a"])

    def test_accepts_g1_single_reviewer_rights_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, _ = _fixture(
                root, reviewer_ids=["ai:openai:gpt-6:rights-reviewer"], adjudicator_id=None,
            )
            digest = hashlib.sha256(rights_path.read_bytes()).hexdigest()
            report = validate_source_receipts(
                sources=[source], receipts_path=rights_path,
                expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                base_dir=root, review_tier_by_source={"source-a": "G1"},
                now=datetime(2026, 11, 29, tzinfo=timezone.utc),
            )
        self.assertEqual(report["source_ids"], ["source-a"])

    def test_g1_single_reviewer_is_not_allowed_without_explicit_g1_tier(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(
                root, reviewer_ids=["ai:provider:model:reviewer-a"], adjudicator_id=None,
            )
            with self.assertRaisesRegex(ValueError, "G3 requires two distinct reviewers"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                )

    def test_rejects_human_identity_in_ai_rights_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(
                root, reviewer_ids=["human-reviewer", "ai:provider:model:reviewer-b"],
            )
            with self.assertRaisesRegex(ValueError, "ai: prefix"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                )
    def test_rejects_receipt_scoped_to_a_different_split(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(root, split_scope="dev")
            with self.assertRaisesRegex(ValueError, "not required split train"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root, required_scopes={"source-a": "train"},
                )

    def test_rejects_wrong_training_purpose(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(
                root, allowed_uses=["classiang_native_graph_training"],
            )
            with self.assertRaisesRegex(ValueError, "not authorized"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                )

    def test_rejects_one_immutable_source_object_aliased_by_multiple_source_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(root)
            source_b = {
                **source,
                "source_id": "source-b",
                "source_family_id": "family-b",
                "source_uri": "https://example.test/catalog/source-b",
                "source_object_path": "source-b.txt",
            }
            (root / "source-b.txt").write_bytes((root / "source.txt").read_bytes())
            with self.assertRaisesRegex(ValueError, "aliased by multiple source IDs"):
                validate_source_receipts(
                    sources=[source, source_b], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                )

    def test_rejects_source_object_byte_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(root)
            (root / "source.txt").write_bytes(b"mutated")
            with self.assertRaisesRegex(ValueError, "content digest mismatch"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                )

    def test_rejects_expired_receipt(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(
                root, expires_at="2026-11-28T00:00:00Z",
            )
            with self.assertRaisesRegex(ValueError, "expired"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                    now=datetime(2026, 11, 29, tzinfo=timezone.utc),
                )

    def test_rejects_noncommercial_only_scope(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(root, noncommercial_only=True)
            with self.assertRaisesRegex(ValueError, "non-commercial-only"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                )

    def test_rejects_missing_or_extra_receipts(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(root)
            (root / "source-b.txt").write_bytes((root / "source.txt").read_bytes())
            source_b = {
                **source, "source_id": "source-b",
                "source_object_path": "source-b.txt",
                "source_object_id": "transcription-b",
            }
            with self.assertRaisesRegex(ValueError, "missing source rights receipts"):
                validate_source_receipts(
                    sources=[source, source_b],
                    receipts_path=rights_path, expected_sha256=digest,
                    required_use=TEXT_SPAN_TRAINING, base_dir=root,
                )

    def test_rejects_non_independent_adjudicator(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, rights_path, digest = _fixture(root, adjudicator_id="ai:provider:model:reviewer-a")
            with self.assertRaisesRegex(ValueError, "independent adjudicator"):
                validate_source_receipts(
                    sources=[source], receipts_path=rights_path,
                    expected_sha256=digest, required_use=TEXT_SPAN_TRAINING,
                    base_dir=root,
                )


if __name__ == "__main__":
    unittest.main()
