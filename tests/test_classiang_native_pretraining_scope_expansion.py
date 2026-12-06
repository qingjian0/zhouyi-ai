import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

from prototype.classiang_native_pretraining_scope_expansion import (
    CTEXT, CTEXT_ALL, NOPUZZLE, admit, excluded, lic, m1_span,
    key, spec, decision_ok,
)

def sha(data):
    return hashlib.sha256(data).hexdigest()

def valid_decision():
    return {
        "decision_id": "zhouyi-ai.native-classiang-source-scope-expansion-20261206-v1",
        "authorization_mode": "ai_delegated_internal_project_use",
        "reviewer_id": "ai:openai:gpt-6:source-rights-reviewer",
        "review_tier": "G1",
        "required_use": ["native_language_model_training", "unsupervised_byte_lm_pretraining"],
        "training_boundary": {"external_rights_granted_by_ai": False},
        "decisions": [
            {"source_id": "gujilab-pinned-cc0-train-dev-record-spans-v1",
             "snapshot": "09a6873e46760f20027e20bf48814f5c5cc05d66",
             "license_id": "CC0-1.0", "authorized_train_dev_records": 9799,
             "authorized_source_families": 25, "allowed_uses": ["native_language_model_training", "unsupervised_byte_lm_pretraining"]},
            {"source_id": "ect-krp-pinned-cc-by-sa-train-dev-record-spans-v1",
             "snapshot": "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
             "license_id": "CC BY-SA 4.0", "authorized_train_dev_records": 640,
             "authorized_source_families": 45,
             "license_evidence": ["https://creativecommons.org/licenses/by-sa/4.0/"],
             "conditions": ["attribution", "share-alike"], "allowed_uses": ["native_language_model_training", "unsupervised_byte_lm_pretraining"]},
            {"receipt_id": "ai-rights-g1-gujilab-zhouyi-jing-spans-20261204"},
            {"receipt_id": "ai-rights-g1-gujilab-ten-wings-shuogua-20261203"},
            {"receipt_id": "ai-rights-g1-gujilab-ten-wings-xici-lower-20261203"},
        ],
        "explicit_exclusions": {
            "ctext_records": [{"work_id": w, "upstream_record_id": r} for w, r in CTEXT_ALL],
            "source_families": [{"source_family_id": "nopuzzle_zhiyi_wikisource",
                                 "expected_train_dev_records": 296}],
        },
    }

class ExpandedScopeTests(unittest.TestCase):
    def make_db(self, path, *, gap=False, corrupt=False):
        db = sqlite3.connect(path)
        db.executescript("""
          CREATE TABLE ingest_documents (
            document_id TEXT PRIMARY KEY, source_name TEXT NOT NULL,
            chunk_bytes INTEGER NOT NULL, next_byte_offset INTEGER NOT NULL,
            next_ordinal INTEGER NOT NULL, complete INTEGER NOT NULL,
            manifest_digest TEXT, manifest_chunks INTEGER, manifest_bytes INTEGER,
            chunk_generation INTEGER NOT NULL, manifest_generation INTEGER
          );
          CREATE TABLE evidence_chunks (
            chunk_id TEXT PRIMARY KEY, document_id TEXT NOT NULL, ordinal INTEGER NOT NULL,
            byte_start INTEGER NOT NULL, byte_end INTEGER NOT NULL, text_utf8 BLOB NOT NULL,
            content_sha256 TEXT NOT NULL, token_count INTEGER
          );
        """)
        raw = b"0123456789abcdef"
        db.execute("INSERT INTO ingest_documents VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   ("doc-1", "https://example.test/text.json#records=1",
                    8, len(raw), 2, 1, "manifest-sha256:test", 2, len(raw), 1, 1))
        first, second = raw[:8], raw[8:]
        db.execute("INSERT INTO evidence_chunks VALUES (?,?,?,?,?,?,?,?)",
                   ("c1", "doc-1", 0, 0, len(first), first,
                    "0" * 64 if corrupt else sha(first), None))
        second_start = 9 if gap else 8
        db.execute("INSERT INTO evidence_chunks VALUES (?,?,?,?,?,?,?,?)",
                   ("c2", "doc-1", 1, second_start, second_start + len(second),
                    second, sha(second), None))
        db.commit()
        db.close()
        return raw

    def test_reads_exact_span_across_chunk_boundary(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m1.sqlite"
            raw = self.make_db(path)
            db = sqlite3.connect(path)
            value, metadata = m1_span(db, "doc-1", 3, 13)
            db.close()
            self.assertEqual(value, raw[3:13])
            self.assertEqual(metadata["manifest_digest"], "manifest-sha256:test")
            self.assertEqual(metadata["manifest_bytes"], len(raw))

    def test_rejects_gap_in_m1_span(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m1.sqlite"
            self.make_db(path, gap=True)
            db = sqlite3.connect(path)
            with self.assertRaisesRegex(ValueError, "M1 span gap"):
                m1_span(db, "doc-1", 0, 16)
            db.close()

    def test_rejects_corrupt_m1_chunk(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "m1.sqlite"
            self.make_db(path, corrupt=True)
            db = sqlite3.connect(path)
            with self.assertRaisesRegex(ValueError, "M1 chunk SHA mismatch"):
                m1_span(db, "doc-1", 0, 8)
            db.close()

    def test_holds_only_exact_ctext_and_wikisource_scope(self):
        for work, record in CTEXT:
            self.assertEqual(excluded({"work_id": work, "upstream_record_id": record}), "ctext")
        for work, record in CTEXT_ALL - CTEXT:
            self.assertIsNone(excluded({"work_id": work, "upstream_record_id": record}))
        self.assertEqual(excluded({"source_family_id": "nopuzzle_zhiyi_wikisource"}), "nopuzzle")
        self.assertIsNone(excluded({"source_family_id": "xunzi", "work_id": "xunzi",
                                    "upstream_record_id": "KR3a0002_001"}))
        self.assertEqual(len(CTEXT), 4)
        self.assertIn("nopuzzle_zhiyi_wikisource", NOPUZZLE)

    def test_admit_binds_each_row_without_gold_promotion(self):
        text = "學而時習之"
        row = {
            "license_id": "CC0-1.0", "work_id": "lunyu", "upstream_record_id": "lunyu#1",
            "source_uri": "https://example.test/lunyu.json#record=lunyu#1",
            "upstream_commit": "pinned", "text": text, "text_sha256": sha(text.encode()),
            "training_eligible": False, "semantic_gold_admitted": False,
        }
        result = admit(row, "decision-1", "receipt-1", allowed_uses=["unsupervised_byte_lm_pretraining"])
        self.assertTrue(result["unsupervised_pretraining_permitted"])
        self.assertEqual(result["unsupervised_pretraining_review_source_text_sha256"], row["text_sha256"])
        self.assertEqual(result["unsupervised_pretraining_review_source_uri"], row["source_uri"])
        self.assertEqual(result["unsupervised_pretraining_review_source_decision_id"], "decision-1")
        self.assertEqual(result["unsupervised_pretraining_review_receipt_id"], "receipt-1")
        self.assertFalse(result["semantic_gold_admitted"])
        self.assertFalse(result["training_eligible"])
        self.assertEqual(lic("CC BY-SA 4.0"), "CC-BY-SA-4.0")
        self.assertEqual(key(result), ("CC0-1.0", "lunyu", "lunyu#1"))

    def test_split_spec_binds_exact_jsonl_serialization(self):
        rows = [{"source_family_id": "lunyu", "work_id": "lunyu"},
                {"source_family_id": "mengzi", "work_id": "mengzi"}]
        result = spec(rows, "train.jsonl")
        raw = b"".join((json.dumps(x, ensure_ascii=False, sort_keys=True,
                                  separators=(",", ":")) + "\n").encode() for x in rows)
        self.assertEqual(result["sha256"], sha(raw))
        self.assertEqual(result["record_count"], 2)
        self.assertEqual(result["utf8_bytes"], len(raw))

    def test_admit_rejects_generic_language_training_permission(self):
        row = {"license_id": "CC0-1.0", "work_id": "lunyu", "text_sha256": "a" * 64,
               "source_uri": "https://example.test/lunyu", "upstream_commit": "pinned"}
        with self.assertRaisesRegex(ValueError, "explicit unsupervised byte-LM pretraining authorization"):
            admit(row, "decision-1", allowed_uses=["native_language_model_training"])

    def test_decision_requires_explicit_byte_lm_use_for_each_cohort(self):
        decision = valid_decision()
        decision["required_use"].remove("unsupervised_byte_lm_pretraining")
        with self.assertRaisesRegex(ValueError, "explicit unsupervised byte-LM pretraining authorization"):
            decision_ok(decision)
        decision = valid_decision()
        decision["decisions"][0]["allowed_uses"].remove("unsupervised_byte_lm_pretraining")
        with self.assertRaisesRegex(ValueError, "Gujilab decision scope mismatch or byte-LM use not authorized"):
            decision_ok(decision)
        decision = valid_decision()
        decision["decisions"][1]["allowed_uses"].remove("unsupervised_byte_lm_pretraining")
        with self.assertRaisesRegex(ValueError, "ECT-KRP decision scope mismatch or byte-LM use not authorized"):
            decision_ok(decision)

    def test_decision_rejects_external_rights_claim(self):
        decision = valid_decision()
        decision["training_boundary"]["external_rights_granted_by_ai"] = True
        with self.assertRaisesRegex(ValueError, "external rights boundary"):
            decision_ok(decision)

    def test_decision_accepts_exact_pinned_internal_scope(self):
        decision_ok(valid_decision())

if __name__ == "__main__":
    unittest.main()
