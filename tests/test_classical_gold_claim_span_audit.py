from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

from prototype.classical_gold_claim_span_audit import audit_claim_suggestions
from prototype.evidence_ref_resolver import SQLiteEvidenceRefResolver
from prototype.streaming_evidence_ingest import SQLiteEvidenceIngestor


class ClassicalGoldClaimSpanAuditTests(unittest.TestCase):
    def test_verifies_multichunk_utf8_quotes_and_reports_duplicates_and_overlap(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "m1.sqlite3"
            ingestor = SQLiteEvidenceIngestor(database)
            resolver = SQLiteEvidenceRefResolver(database)
            raw = "甲乙丙丁戊己".encode("utf-8")
            result = ingestor.ingest(
                "doc-classical", "classical.txt", io.BytesIO(raw), chunk_bytes=6,
            )
            self.assertTrue(result.complete)
            quote = "乙丙丁"
            start = len("甲".encode("utf-8"))
            end = start + len(quote.encode("utf-8"))

            def suggestion(suggestion_id, quote_start, quote_end):
                selected_refs = []
                assembled = bytearray()
                cursor = quote_start
                for chunk in ingestor.get_chunks("doc-classical", limit=20):
                    reference = resolver.make_reference("doc-classical", chunk.chunk_id)
                    overlap_start = max(quote_start, reference.byte_start)
                    overlap_end = min(quote_end, reference.byte_end)
                    if overlap_end <= overlap_start:
                        continue
                    self.assertEqual(overlap_start, cursor)
                    resolved = resolver.resolve(reference)
                    chunk_raw = resolved.text.encode("utf-8")
                    selected = chunk_raw[
                        overlap_start - reference.byte_start:
                        overlap_end - reference.byte_start
                    ]
                    assembled.extend(selected)
                    selected_refs.append({
                        "document_id": reference.document_id,
                        "chunk_id": reference.chunk_id,
                        "content_sha256": reference.content_sha256,
                        "byte_start": reference.byte_start,
                        "byte_end": reference.byte_end,
                        "source_version": reference.source_version,
                        "span_byte_start": overlap_start,
                        "span_byte_end": overlap_end,
                        "span_sha256": hashlib.sha256(selected).hexdigest(),
                    })
                    cursor = overlap_end
                self.assertEqual(cursor, quote_end)
                selected_text = bytes(assembled).decode("utf-8")
                digest = hashlib.sha256(bytes(assembled)).hexdigest()
                return {
                    "schema_version": "classical-existing-claim-suggestion-v1",
                    "suggestion_id": suggestion_id,
                    "suggestion_status": "unreviewed_candidate_reuse",
                    "work_id": "xunzi",
                    "license_id": "CC BY-SA 4.0",
                    "m1_quote_span": {
                        "document_id": "doc-classical",
                        "byte_start": quote_start,
                        "byte_end": quote_end,
                        "span_sha256": digest,
                        "m1_evidence_spans": selected_refs,
                    },
                    "matched_m1_source_text": selected_text,
                    "quote_sha256": digest,
                    "match_method": "exact",
                    "gold_admitted": False,
                    "training_eligible": False,
                }

            rows = [
                suggestion("claim-a", start, end),
                suggestion("claim-b", start, end),
                suggestion("claim-c", len("甲乙".encode("utf-8")), end),
            ]
            suggestions_path = root / "suggestions.jsonl"
            suggestions_path.write_text(
                "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                encoding="utf-8",
            )

            report = audit_claim_suggestions(suggestions_path, database)
            self.assertEqual(report["suggestion_count"], 3)
            self.assertEqual(report["verified_count"], 3)
            self.assertEqual(report["verified_document_count"], 1)
            self.assertEqual(report["exact_duplicate_span_group_count"], 1)
            self.assertEqual(report["overlap_pair_count"], 2)
            self.assertEqual(report["gold_admitted"], 0)
            self.assertEqual(report["training_eligible"], 0)

    def test_rejects_span_that_does_not_match_immutable_m1_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            database = root / "m1.sqlite3"
            ingestor = SQLiteEvidenceIngestor(database)
            resolver = SQLiteEvidenceRefResolver(database)
            raw = b"alpha beta"
            result = ingestor.ingest(
                "doc-tamper", "tamper.txt", io.BytesIO(raw), chunk_bytes=64,
            )
            self.assertTrue(result.complete)
            reference = resolver.make_reference(
                "doc-tamper", ingestor.get_chunks("doc-tamper", limit=2)[0].chunk_id,
            )
            quote = b"alpha"
            row = {
                "schema_version": "classical-existing-claim-suggestion-v1",
                "suggestion_id": "bad-span",
                "suggestion_status": "unreviewed_candidate_reuse",
                "work_id": "xunzi",
                "license_id": "CC BY-SA 4.0",
                "m1_quote_span": {
                    "document_id": "doc-tamper",
                    "byte_start": 0,
                    "byte_end": 5,
                    "span_sha256": hashlib.sha256(b"wrong").hexdigest(),
                    "m1_evidence_spans": [{
                        "document_id": reference.document_id,
                        "chunk_id": reference.chunk_id,
                        "content_sha256": reference.content_sha256,
                        "byte_start": reference.byte_start,
                        "byte_end": reference.byte_end,
                        "source_version": reference.source_version,
                        "span_byte_start": 0,
                        "span_byte_end": 5,
                        "span_sha256": hashlib.sha256(quote).hexdigest(),
                    }],
                },
                "matched_m1_source_text": "wrong",
                "quote_sha256": hashlib.sha256(b"wrong").hexdigest(),
                "match_method": "exact",
                "gold_admitted": False,
                "training_eligible": False,
            }
            suggestions_path = root / "suggestions.jsonl"
            suggestions_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "quote span SHA-256 mismatch"):
                audit_claim_suggestions(suggestions_path, database)


if __name__ == "__main__":
    unittest.main()
