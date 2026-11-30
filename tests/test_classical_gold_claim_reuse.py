import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from prototype.classical_gold_claim_reuse import build_existing_claim_reuse


class ClassicalGoldClaimReuseTests(unittest.TestCase):
    def _queue_row(self, *, case_id="case-xunzi-1", text="荀子文本材料"):
        raw = text.encode("utf-8")
        return {
            "case_id": case_id,
            "work_id": "xunzi",
            "license_id": "CC BY-SA 4.0",
            "text": text,
            "text_sha256": hashlib.sha256(raw).hexdigest(),
            "m1_record_span": {
                "document_id": "doc-xunzi",
                "byte_start": 100,
                "byte_end": 100 + len(raw),
                "span_sha256": hashlib.sha256(raw).hexdigest(),
            },
            "m1_evidence_refs": [
                {
                    "document_id": "doc-xunzi",
                    "chunk_id": "chunk-a",
                    "content_sha256": "a" * 64,
                    "byte_start": 96,
                    "byte_end": 109,
                    "source_version": "manifest-sha256:" + "b" * 64,
                },
                {
                    "document_id": "doc-xunzi",
                    "chunk_id": "chunk-b",
                    "content_sha256": "c" * 64,
                    "byte_start": 109,
                    "byte_end": 127,
                    "source_version": "manifest-sha256:" + "b" * 64,
                },
            ],
        }

    def _write_inputs(self, root: Path, queue_rows, corpus_rows):
        queue = root / "queue"
        queue.mkdir()
        (queue / "cc0.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in queue_rows),
            encoding="utf-8",
        )
        (queue / "cc_by_sa_4.0.jsonl").write_text("", encoding="utf-8")
        corpus = root / "classical_xiang_corpus.json"
        corpus.write_text(json.dumps(corpus_rows, ensure_ascii=False), encoding="utf-8")
        return queue, corpus

    def test_reuses_existing_claim_with_exact_multichunk_m1_quote_span(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            claim = {
                "claim_id": "xunzi-claim-1",
                "claim_kind": "textual_observation",
                "subject": "同类",
                "predicate": "感官知觉条件相同",
                "object": "比方疑似而通",
                "review_status": "unreviewed",
            }
            corpus = [{
                "record_id": "xunzi-record-1",
                "source_type": "classical_text",
                "work": {"title": "荀子·正名"},
                "locator": {"chapter": "正名", "section_or_line": "正名篇句"},
                "text": "子文本",
                "claims": [claim],
            }]
            queue, corpus_path = self._write_inputs(root, [self._queue_row()], corpus)
            report = build_existing_claim_reuse(
                review_queue_dir=queue,
                existing_corpus_path=corpus_path,
            )
            self.assertEqual(report["exact_match_record_count"], 1)
            self.assertEqual(report["matched_claim_count"], 1)
            self.assertEqual(report["suggestion_count"], 1)
            self.assertEqual(report["gold_admitted"], 0)
            self.assertEqual(report["training_eligible"], 0)
            row = json.loads((queue / "existing_claim_suggestions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["review_task_case_id"], "case-xunzi-1")
            self.assertEqual(row["existing_claim"], claim)
            self.assertEqual(row["existing_review_status"], "unreviewed")
            self.assertEqual(row["m1_quote_span"]["byte_start"], 103)
            self.assertEqual(row["m1_quote_span"]["byte_end"], 112)
            self.assertEqual(len(row["m1_quote_span"]["m1_evidence_spans"]), 2)
            spans = row["m1_quote_span"]["m1_evidence_spans"]
            self.assertEqual(
                [(item["span_byte_start"], item["span_byte_end"]) for item in spans],
                [(103, 109), (109, 112)],
            )
            self.assertEqual(
                [item["span_sha256"] for item in spans],
                [
                    hashlib.sha256("子文".encode("utf-8")).hexdigest(),
                    hashlib.sha256("本".encode("utf-8")).hexdigest(),
                ],
            )


    @unittest.skipUnless(importlib.util.find_spec("opencc"), "optional OpenCC matcher is not installed")
    def test_simplified_traditional_alignment_uses_opencc_without_changing_m1_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = [{
                "record_id": "xunzi-s2t",
                "source_type": "classical_text",
                "work": {"title": "荀子·正名"},
                "text": "推类之法",
                "claims": [{"claim_id": "c1", "review_status": "unreviewed"}],
            }]
            queue, corpus_path = self._write_inputs(root, [self._queue_row(text="推類之法")], corpus)
            report = build_existing_claim_reuse(
                review_queue_dir=queue,
                existing_corpus_path=corpus_path,
            )
            self.assertTrue(report["opencc_s2t_available"])
            self.assertEqual(report["normalized_match_record_count"], 1)
            row = json.loads((queue / "existing_claim_suggestions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["matched_m1_source_text"], "推類之法")
            self.assertEqual(row["original_candidate_quote"], "推类之法")
            self.assertEqual(row["match_method"], "opencc_s2t_and_punctuation_whitespace_normalized")

    def test_commentarial_and_non_target_material_is_not_mapped_to_the_16_books(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = [
                {
                    "record_id": "commentary-1",
                    "source_type": "historical_commentary",
                    "work": {"title": "周易要义（引《系辞》）"},
                    "text": "子文本",
                    "claims": [{"claim_id": "c1"}],
                },
                {
                    "record_id": "commentary-2",
                    "source_type": "historical_commentary",
                    "work": {"title": "荀子·正名"},
                    "text": "荀子文本材料",
                    "claims": [{"claim_id": "c2"}],
                },
                {
                    "record_id": "modern-1",
                    "source_type": "modern_scholarship",
                    "work": {"title": "荀子·正名"},
                    "text": "荀子文本材料",
                    "claims": [{"claim_id": "c3"}],
                },
            ]
            queue, corpus_path = self._write_inputs(root, [self._queue_row()], corpus)
            report = build_existing_claim_reuse(
                review_queue_dir=queue,
                existing_corpus_path=corpus_path,
            )
            self.assertEqual(report["outside_16_book_scope_record_count"], 3)
            self.assertEqual(report["suggestion_count"], 0)
            audit = [
                json.loads(line)
                for line in (queue / "existing_claim_alignment_audit.jsonl").read_text(encoding="utf-8").splitlines()
            ]
            self.assertTrue(all(row["status"] == "outside_16_book_scope" for row in audit))
            self.assertEqual([row["source_type"] for row in audit], [
                "historical_commentary", "historical_commentary", "modern_scholarship",
            ])


    def test_punctuation_normalized_match_preserves_exact_m1_source_bytes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = [{
                "record_id": "xunzi-punctuation",
                "source_type": "classical_text",
                "work": {"title": "荀子·正名"},
                "text": "子，文本。",
                "claims": [{"claim_id": "c1", "review_status": "unreviewed"}],
            }]
            queue, corpus_path = self._write_inputs(root, [self._queue_row()], corpus)
            report = build_existing_claim_reuse(
                review_queue_dir=queue,
                existing_corpus_path=corpus_path,
            )
            self.assertEqual(report["normalized_match_record_count"], 1)
            self.assertEqual(report["suggestion_count"], 1)
            row = json.loads((queue / "existing_claim_suggestions.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(row["match_method"], "punctuation_whitespace_normalized")
            self.assertEqual(row["original_candidate_quote"], "子，文本。")
            self.assertEqual(row["matched_m1_source_text"], "子文本")
            self.assertEqual(row["m1_quote_span"]["byte_start"], 103)
            self.assertEqual(row["m1_quote_span"]["byte_end"], 112)

    def test_ellipsis_is_a_hard_boundary_not_removed_during_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self._queue_row(text="甲乙……丙丁")
            raw = row["text"].encode("utf-8")
            row["text_sha256"] = hashlib.sha256(raw).hexdigest()
            row["m1_record_span"]["byte_end"] = row["m1_record_span"]["byte_start"] + len(raw)
            corpus = [{
                "record_id": "xunzi-ellipsis",
                "source_type": "classical_text",
                "work": {"title": "荀子·正名"},
                "text": "乙丙",
                "claims": [{"claim_id": "c1"}],
            }]
            queue, corpus_path = self._write_inputs(root, [row], corpus)
            report = build_existing_claim_reuse(
                review_queue_dir=queue,
                existing_corpus_path=corpus_path,
            )
            self.assertEqual(report["suggestion_count"], 0)
            self.assertEqual(report["unmatched_record_count"], 1)

    def test_ambiguous_exact_match_is_reported_without_attaching_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = [{
                "record_id": "xunzi-ambiguous",
                "source_type": "classical_text",
                "work": {"title": "荀子·正名"},
                "text": "子文本",
                "claims": [{"claim_id": "c1"}],
            }]
            queue, corpus_path = self._write_inputs(
                root,
                [self._queue_row(case_id="xunzi-a"), self._queue_row(case_id="xunzi-b")],
                corpus,
            )
            report = build_existing_claim_reuse(
                review_queue_dir=queue,
                existing_corpus_path=corpus_path,
            )
            self.assertEqual(report["ambiguous_record_count"], 1)
            self.assertEqual(report["suggestion_count"], 0)
            audit = json.loads((queue / "existing_claim_alignment_audit.jsonl").read_text(encoding="utf-8"))
            self.assertEqual(audit["status"], "ambiguous_exact_m1_match")

    def test_ascii_ellipsis_is_a_hard_boundary_and_cannot_be_bridged(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self._queue_row(text="前文...后文")
            corpus = [{
                "record_id": "xunzi-ellipsis",
                "source_type": "classical_text",
                "work": {"title": "荀子·正名"},
                "text": "前文后文",
                "claims": [{"claim_id": "c-ellipsis"}],
            }]
            queue, corpus_path = self._write_inputs(root, [row], corpus)
            report = build_existing_claim_reuse(
                review_queue_dir=queue,
                existing_corpus_path=corpus_path,
            )
            self.assertEqual(report["unmatched_record_count"], 1)
            self.assertEqual(report["suggestion_count"], 0)
            audit = json.loads(
                (queue / "existing_claim_alignment_audit.jsonl").read_text(encoding="utf-8")
            )
            self.assertEqual(audit["status"], "no_unique_normalized_m1_match")

    def test_queue_text_digest_is_rechecked_before_claim_alignment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = self._queue_row()
            row["text_sha256"] = "0" * 64
            corpus = [{
                "record_id": "xunzi-1",
                "source_type": "classical_text",
                "work": {"title": "荀子·正名"},
                "text": "子文本",
                "claims": [{"claim_id": "c1"}],
            }]
            queue, corpus_path = self._write_inputs(root, [row], corpus)
            with self.assertRaisesRegex(ValueError, "text digest mismatch"):
                build_existing_claim_reuse(
                    review_queue_dir=queue,
                    existing_corpus_path=corpus_path,
                )


if __name__ == "__main__":
    unittest.main()
