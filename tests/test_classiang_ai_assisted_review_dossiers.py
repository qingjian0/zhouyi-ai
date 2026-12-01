from __future__ import annotations

import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def load_json(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


class ClassiangAIAssistedReviewDossierTests(unittest.TestCase):
    def test_all_141_quote_ranges_and_utf8_offsets_are_exact(self):
        names = (
            "laozi_ai_candidate_claims_v1.json",
            "classical_six_work_ai_candidate_claims_v1.json",
            "classical_twelve_work_ai_candidate_claims_v1.json",
            "classical_twelve_work_ai_candidate_claims_b_v1.json",
        )
        total = 0
        for name in names:
            payload = load_json(name)
            inventory = {
                (row["work_id"], row["source_record_id"]): row
                for row in payload.get("source_records", [])
            }
            for item in payload["entries"]:
                total += 1
                record = item if "source_record_text" in item else inventory[
                    (item["work_id"], item["source_record_id"])
                ]
                source = record["source_record_text"]
                start = item.get("quote_char_start", item.get("quote_codepoint_start"))
                end = item.get("quote_char_end", item.get("quote_codepoint_end"))
                self.assertEqual("".join(list(source)[start:end]), item["quote_text"])
                self.assertEqual(len(source[:start].encode("utf-8")), item["quote_utf8_byte_start"])
                self.assertEqual(len(source[:end].encode("utf-8")), item["quote_utf8_byte_end"])
        self.assertEqual(total, 141)

    def test_integrity_audit_does_not_promote_candidates(self):
        audit = load_json("classical_ai_claim_integrity_audit_v1.json")
        total = audit["totals"]
        self.assertEqual(total["candidate_claims"], 141)
        self.assertEqual(total["exact_codepoint_quote_matches"], 141)
        self.assertEqual(total["exact_utf8_byte_offset_matches"], 141)
        self.assertEqual(total["verified_membership_in_existing_16_work_m19_queue"], 45)
        self.assertEqual(total["outside_current_16_work_m19_queue"], 96)
        for field in ("human_reviews", "adjudications", "m2_gold_spans",
                      "source_specific_rights_receipts", "gold_admitted", "training_eligible"):
            self.assertEqual(total[field], 0)

    def test_laozi_ai_second_pass_is_not_human_review(self):
        review = load_json("laozi_ai_second_pass_review_v1.json")
        self.assertEqual(review["counts"]["candidates_reviewed"], 15)
        self.assertIn("not a human reviewer", review["reviewer_type"])
        self.assertEqual(len(review["reviews"]), 15)
        for row in review["reviews"]:
            self.assertEqual(row["m19_human_review_status"], "pending")
            self.assertEqual(row["m19_independent_review_count"], 0)
            self.assertEqual(row["m19_adjudication_status"], "not_performed")
            self.assertEqual(row["m2_gold_span_count"], 0)
            self.assertEqual(row["rights_decision_status"], "pending_human_review")
            self.assertIsNone(row["rights_receipt_id"])
            self.assertFalse(row["gold_admitted"])
            self.assertFalse(row["training_eligible"])

    def test_ai_attestation_is_explicit_and_cannot_replace_human_or_legal_approval(self):
        attestation = load_json("classiang_ai_review_attestation_v1.json")
        self.assertEqual(attestation["reviewer"]["reviewer_type"], "AI system")
        self.assertIsNone(attestation["reviewer"]["cryptographic_signature"])
        self.assertTrue(attestation["authorization"]["user_authorized_ai_work"])
        self.assertEqual(attestation["ai_review_decision"]["outcome"],
                         "approved_for_pre_review_packet_only")
        self.assertFalse(attestation["independence_and_conflicts"]["independent_human_review"])
        self.assertFalse(attestation["independence_and_conflicts"]["independent_human_adjudication"])
        self.assertFalse(attestation["rights_and_legal_boundary"]["rightsholder_authorization_issued"])
        self.assertFalse(attestation["rights_and_legal_boundary"]["legal_approval_issued"])
        self.assertEqual(attestation["rights_and_legal_boundary"]["rights_receipts_created"], 0)

    def test_rights_dossier_is_not_an_approved_receipt(self):
        dossier = load_json("classical_source_rights_ai_dossier_v1.json")
        self.assertEqual(dossier["status"], "ai_due_diligence_only_not_a_rights_receipt")
        self.assertEqual(dossier["receipt_boundary"]["receipts_created"], 0)
        self.assertEqual(dossier["receipt_boundary"]["approved_training_receipts"], 0)
        self.assertFalse(dossier["receipt_boundary"]["ai_may_issue_receipt"])
        for source in dossier["sources"]:
            self.assertIsNone(source["receipt_id"])
            self.assertFalse(source["training_use_allowed"])


if __name__ == "__main__":
    unittest.main()
