import hashlib
import json
import tempfile
import unittest
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from prototype.training_rights_receipts import (
    TrainingRightsError, verify_training_rights_receipts,
    verify_training_rights_for_admission_file,
)


def _receipt(**overrides):
    payload = {
        "schema_version": 1,
        "receipt_id": "rights-001",
        "document_id": "m1-doc-001",
        "source_version": "manifest-sha256:" + "a" * 64,
        "source_lineage": ["zhouyi-jing", "sibu-congkan-1922", "commons-djvu-2017"],
        "object_kind": "project_transcription",
        "object_id": "project-text-object-001",
        "textual_layer": "received-base-text-only",
        "license_id": "CC0-1.0",
        "decision": "approved",
        "allowed_uses": ["native_language_model_training"],
        "rights_basis": "Source-specific rights review and project-owned transcription declaration",
        "evidence_uris": ["https://example.org/rights-review/001"],
        "reviewer_ids": ["ai:provider:model:rights-reviewer-a", "ai:provider:model:rights-reviewer-b"],
        "adjudicator_id": "ai:provider:model:rights-adjudicator",
        "review_tier": "G2",
        "reviewed_at": "2026-11-29T00:00:00Z",
        "expires_at": None,
        "revoked_at": None,
        "noncommercial_only": False,
    }
    payload.update(overrides)
    return payload


@dataclass(frozen=True)
class _EvidenceRefFixture:
    document_id: str
    source_version: str


class TrainingRightsReceiptTests(unittest.TestCase):
    def _verify(self, payload, required=None, required_use="native_language_model_training"):
        required = required or {
            "m1-doc-001": (
                "manifest-sha256:" + "a" * 64,
                ("zhouyi-jing", "sibu-congkan-1922", "commons-djvu-2017"),
            )
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rights.jsonl"
            path.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
            return verify_training_rights_receipts(
                path, required_documents=required, required_use=required_use,
            )

    def test_exact_source_specific_training_permission_passes(self):
        receipts = self._verify(_receipt())
        self.assertEqual([item.receipt_id for item in receipts], ["rights-001"])

    def test_g1_ai_rights_receipt_accepts_one_reviewer_without_adjudicator(self):
        receipts = self._verify(_receipt(
            review_tier="G1",
            reviewer_ids=["ai:openai:gpt-6:rights-reviewer"],
            adjudicator_id=None,
        ))
        self.assertEqual(receipts[0].review_tier, "G1")
        self.assertIsNone(receipts[0].adjudicator_id)

    def test_g1_rejects_adjudicator(self):
        with self.assertRaisesRegex(TrainingRightsError, "must not claim an adjudicator"):
            self._verify(_receipt(
                review_tier="G1",
                reviewer_ids=["ai:openai:gpt-6:rights-reviewer"],
            ))

    def test_rights_receipt_rejects_non_ai_reviewer_identity(self):
        with self.assertRaisesRegex(TrainingRightsError, "ai: prefix"):
            self._verify(_receipt(
                reviewer_ids=["human-reviewer-a", "ai:provider:model:rights-reviewer-b"],
            ))
    def test_persisted_g1_ai_receipts_bind_exact_m1_documents(self):
        root = Path(__file__).resolve().parents[1]
        rights_path = root / "data" / "classical_m1_ai_rights_receipts_g1_2026-12-03.jsonl"
        required = {
            "upstream-candidate:gujilab-ten-wings:zhouyi_shiyi:shuogua:455687b5201f1573": (
                "manifest-sha256:3c4b6880023c66a4360d6a6d35e7a6deac52c321604939b6a6ae9b7817e3d83e",
                ("zhouyi_shiyi", "pending-edition:zhouyi_shiyi:09a6873e46760f20027e20bf48814f5c5cc05d66",
                 ".cache/upstream-classical-gold/upstream_raw/gujilab/zhouyi.json"),
            ),
            "upstream-candidate:gujilab-ten-wings:zhouyi_shiyi:xici_lower:13682277d1a6a5ba": (
                "manifest-sha256:a669e44e019cb85d8726ebea35488f0a51d7f371d46c77379579ab1c6f69ff49",
                ("zhouyi_shiyi", "pending-edition:zhouyi_shiyi:09a6873e46760f20027e20bf48814f5c5cc05d66",
                 ".cache/upstream-classical-gold/upstream_raw/gujilab/zhouyi.json"),
            ),
            "upstream-candidate:ect-krp:mozi:1327ebcc73d6f7f8": (
                "manifest-sha256:e7f812a64aefb49bbb46ae9c6e9107f2a48b2594a51953a15866319bdf81fd42",
                ("mozi", "pending-edition:mozi:b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
                 ".cache/upstream-classical-gold/upstream_raw/ect_krp/KR3j0002.jsonl"),
            ),
            "upstream-candidate:ect-krp:xunzi:ece9ea6485737152": (
                "manifest-sha256:bc94384f1915509386f6605e8fa1c75f51bd9775341f4b848ce3ac404ca9b715",
                ("xunzi", "pending-edition:xunzi:b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
                 ".cache/upstream-classical-gold/upstream_raw/ect_krp/KR3a0002.jsonl"),
            ),
            "upstream-candidate:ect-krp:lvshi_chunqiu:2bbb1c1412386fbb": (
                "manifest-sha256:53d4537adf24d921ee830fb832a812062742694da1613ddfe65de0c201f13e90",
                ("lvshi_chunqiu", "pending-edition:lvshi_chunqiu:b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
                 ".cache/upstream-classical-gold/upstream_raw/ect_krp/KR3j0009.jsonl"),
            ),
            "upstream-candidate:ect-krp:guan_zi:d6702b854d1b1bdb": (
                "manifest-sha256:1590e0be1c52ee048640b22ce46582b9fe5542a52854c82cc59376384c53034c",
                ("guan_zi", "pending-edition:guan_zi:b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
                 ".cache/upstream-classical-gold/upstream_raw/ect_krp/KR3c0001.jsonl"),
            ),
            "upstream-candidate:ect-krp:zhuangzi:961d67a5e498f831": (
                "manifest-sha256:c8f79f5c7ae78582042274b4a813f59d98c2c372360ba0e0e993b47d0cb1ed57",
                ("zhuangzi", "pending-edition:zhuangzi:b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
                 ".cache/upstream-classical-gold/upstream_raw/ect_krp/KR5c0126.jsonl"),
            ),
            "upstream-candidate:gujilab:zhouyi_jing:ed09bf852780d578": (
                "manifest-sha256:5c0c97d89e353c64856c7a3a5e76ea584ff5abfe75af996201cff9acf14502b0",
                ("zhouyi_jing", "pending-edition:zhouyi_jing:09a6873e46760f20027e20bf48814f5c5cc05d66",
                 ".cache/upstream-classical-gold/upstream_raw/gujilab/zhouyi.json"),
            ),
        }
        receipts = verify_training_rights_receipts(
            rights_path, required_documents=required, required_use="classiang_text_span_training",
        )
        self.assertEqual(len(receipts), 8)
        self.assertTrue(all(item.review_tier == "G1" for item in receipts))
        self.assertTrue(all(len(item.reviewer_ids) == 1 and item.adjudicator_id is None for item in receipts))
        self.assertTrue(all(item.reviewer_ids[0].startswith("ai:") for item in receipts))
    def test_language_permission_does_not_imply_structural_training_permission(self):
        with self.assertRaisesRegex(TrainingRightsError, "does not explicitly permit native_structural_model_training"):
            self._verify(
                _receipt(),
                required_use="native_structural_model_training",
            )

    def test_explicit_structural_training_permission_passes(self):
        receipts = self._verify(
            _receipt(allowed_uses=["native_structural_model_training"]),
            required_use="native_structural_model_training",
        )
        self.assertEqual([item.receipt_id for item in receipts], ["rights-001"])

    def test_missing_document_receipt_fails_closed(self):
        with self.assertRaisesRegex(TrainingRightsError, "coverage mismatch"):
            self._verify(_receipt(), required={
                "another-doc": ("manifest-sha256:" + "a" * 64,
                                ("zhouyi-jing", "edition", "witness"))
            })

    def test_m1_manifest_mismatch_is_rejected(self):
        with self.assertRaisesRegex(TrainingRightsError, "manifest mismatch"):
            self._verify(_receipt(), required={
                "m1-doc-001": ("manifest-sha256:" + "b" * 64,
                               ("zhouyi-jing", "sibu-congkan-1922", "commons-djvu-2017"))
            })

    def test_work_edition_or_witness_mismatch_is_rejected(self):
        with self.assertRaisesRegex(TrainingRightsError, "lineage mismatch"):
            self._verify(_receipt(), required={
                "m1-doc-001": ("manifest-sha256:" + "a" * 64,
                               ("zhouyi-jing", "different-edition", "commons-djvu-2017"))
            })

    def test_rights_coverage_includes_every_m1_reference_resolved_by_m2(self):
        lineage = ("zhouyi-jing", "sibu-congkan-1922", "commons-djvu-2017")
        version = "manifest-sha256:" + "a" * 64
        first = _EvidenceRefFixture(document_id="m1-doc-001", source_version=version)
        second = _EvidenceRefFixture(document_id="m1-doc-002", source_version=version)
        record = SimpleNamespace(
            split=SimpleNamespace(value="train"),
            source_lineage_ids=lineage,
            evidence_refs=(first, second),
            gold_evidence_spans=(SimpleNamespace(evidence_ref=first),),
        )
        admission = {"example_id": "example-001", "m2": {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            admission_path = root / "admission.jsonl"
            rights_path = root / "rights.jsonl"
            admission_path.write_text(
                json.dumps(admission, ensure_ascii=False) + "\n", encoding="utf-8",
            )
            rights_path.write_text(
                json.dumps(_receipt(), ensure_ascii=False) + "\n", encoding="utf-8",
            )
            with patch(
                "prototype.classiang_native_admission._m2_record_from_json",
                return_value=record,
            ):
                with self.assertRaisesRegex(
                    TrainingRightsError, "coverage mismatch.*m1-doc-002",
                ):
                    verify_training_rights_for_admission_file(
                        admission_path=admission_path,
                        rights_receipts_path=rights_path,
                        split="train",
                    )

    def test_admission_and_receipt_digests_bind_the_exact_verified_snapshots(self):
        lineage = ("zhouyi-jing", "sibu-congkan-1922", "commons-djvu-2017")
        version = "manifest-sha256:" + "a" * 64
        first = _EvidenceRefFixture(document_id="m1-doc-001", source_version=version)
        second = _EvidenceRefFixture(document_id="m1-doc-002", source_version=version)
        record = SimpleNamespace(
            split=SimpleNamespace(value="train"),
            source_lineage_ids=lineage,
            evidence_refs=(first, second),
            gold_evidence_spans=(
                SimpleNamespace(evidence_ref=first),
                SimpleNamespace(evidence_ref=second),
            ),
        )
        admission = {"example_id": "example-001", "m2": {}}
        receipts = [
            _receipt(),
            _receipt(
                receipt_id="rights-002",
                document_id="m1-doc-002",
                object_id="project-text-object-002",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            admission_path = root / "admission.jsonl"
            rights_path = root / "rights.jsonl"
            admission_bytes = (json.dumps(admission, ensure_ascii=False) + "\n").encode("utf-8")
            rights_bytes = ("".join(
                json.dumps(item, ensure_ascii=False) + "\n" for item in receipts
            )).encode("utf-8")
            admission_path.write_bytes(admission_bytes)
            rights_path.write_bytes(rights_bytes)
            with patch(
                "prototype.classiang_native_admission._m2_record_from_json",
                return_value=record,
            ):
                result = verify_training_rights_for_admission_file(
                    admission_path=admission_path,
                    rights_receipts_path=rights_path,
                    split="train",
                    required_use="native_language_model_training",
                )
        self.assertEqual(
            result["admission_file_sha256"],
            hashlib.sha256(admission_bytes).hexdigest(),
        )
        self.assertEqual(
            result["rights_file_sha256"],
            hashlib.sha256(rights_bytes).hexdigest(),
        )
        self.assertEqual(result["required_use"], "native_language_model_training")
        self.assertEqual(result["m1_document_count"], 2)

    def test_admission_snapshot_change_during_rights_verification_fails_closed(self):
        lineage = ("zhouyi-jing", "sibu-congkan-1922", "commons-djvu-2017")
        version = "manifest-sha256:" + "a" * 64
        reference = _EvidenceRefFixture(document_id="m1-doc-001", source_version=version)
        record = SimpleNamespace(
            split=SimpleNamespace(value="train"),
            source_lineage_ids=lineage,
            evidence_refs=(reference,),
            gold_evidence_spans=(SimpleNamespace(evidence_ref=reference),),
        )
        admission = {"example_id": "example-001", "m2": {}}
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            admission_path = root / "admission.jsonl"
            rights_path = root / "rights.jsonl"
            admission_path.write_text(json.dumps(admission) + "\n", encoding="utf-8")
            rights_path.write_text(json.dumps(_receipt()) + "\n", encoding="utf-8")
            with patch(
                "prototype.classiang_native_admission._m2_record_from_json",
                return_value=record,
            ), patch(
                "prototype.training_rights_receipts._sha256_file",
                return_value="0" * 64,
            ):
                with self.assertRaisesRegex(
                    TrainingRightsError, "admission file changed during source-rights verification",
                ):
                    verify_training_rights_for_admission_file(
                        admission_path=admission_path,
                        rights_receipts_path=rights_path,
                        split="train",
                    )

    def test_pending_and_denied_decisions_are_rejected(self):
        for decision in ("pending", "denied"):
            with self.subTest(decision=decision):
                with self.assertRaisesRegex(TrainingRightsError, "not approved"):
                    self._verify(_receipt(decision=decision))

    def test_revoked_receipt_is_rejected(self):
        with self.assertRaisesRegex(TrainingRightsError, "revoked"):
            self._verify(_receipt(revoked_at="2026-11-28T00:00:00Z"))

    def test_expired_receipt_is_rejected(self):
        with self.assertRaisesRegex(TrainingRightsError, "expired"):
            self._verify(_receipt(expires_at="2020-01-01T00:00:00Z"))

    def test_cc_by_nc_sa_is_rejected_for_unrestricted_training(self):
        with self.assertRaisesRegex(TrainingRightsError, "non-commercial-only"):
            self._verify(_receipt(license_id="CC BY-NC-SA 4.0"))

    def test_noncommercial_only_flag_is_rejected(self):
        with self.assertRaisesRegex(TrainingRightsError, "non-commercial-only"):
            self._verify(_receipt(noncommercial_only=True))

    def test_scan_is_not_accepted_as_a_training_text_object(self):
        with self.assertRaisesRegex(TrainingRightsError, "scans/facsimiles"):
            self._verify(_receipt(object_kind="facsimile_scan"))

    def test_missing_training_scope_is_rejected(self):
        with self.assertRaisesRegex(TrainingRightsError, "does not explicitly permit"):
            self._verify(_receipt(allowed_uses=["human_verification"]))

    def test_reviewers_and_adjudicator_must_be_independent(self):
        with self.assertRaisesRegex(TrainingRightsError, "independent"):
            self._verify(_receipt(adjudicator_id="ai:provider:model:rights-reviewer-a"))

    def test_rights_evidence_must_be_absolute_http_uri(self):
        with self.assertRaisesRegex(TrainingRightsError, "absolute HTTP"):
            self._verify(_receipt(evidence_uris=["relative/path"]))


if __name__ == "__main__":
    unittest.main()
