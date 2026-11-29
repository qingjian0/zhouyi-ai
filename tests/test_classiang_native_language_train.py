import unittest
import hashlib
from types import SimpleNamespace

try:
    import torch
except ImportError:
    torch = None

if torch is not None:
    from prototype.classiang_native_language import encode_utf8_bytes
    from prototype.observation_contract import EvidenceRef
    from prototype.classiang_native_language_train import (
        AdmittedTextSpan, _batches, _load_admitted_text_spans,
        collate_token_windows, iter_token_windows,
    )


@unittest.skipIf(torch is None, "install the optional model extra to run native language tests")
class NativeLanguageTrainingTests(unittest.TestCase):
    def test_overlapping_windows_preserve_every_next_byte_target(self):
        text = "先天为本，后天为用。类象关系"
        ids = encode_utf8_bytes(text)
        windows = list(iter_token_windows(text, max_seq_len=7))
        self.assertGreater(len(windows), 1)
        self.assertTrue(all(2 <= len(row) <= 7 for row in windows))
        pairs = [pair for row in windows for pair in zip(row[:-1], row[1:])]
        self.assertEqual(pairs, list(zip(ids[:-1], ids[1:])))

    def test_batch_padding_is_only_at_the_end(self):
        batch = collate_token_windows([[1, 4, 5], [1, 6]])
        self.assertEqual(batch.tolist(), [[1, 4, 5], [1, 6, 0]])

    def test_batch_reads_only_the_exact_admitted_m2_byte_span(self):
        raw_text = "甲乙丙丁"
        raw = raw_text.encode("utf-8")
        reference = EvidenceRef(
            document_id="doc-1", chunk_id="chunk-1",
            content_sha256=hashlib.sha256(raw).hexdigest(),
            byte_start=0, byte_end=len(raw), source_version="manifest-sha256:" + "a" * 64,
        )
        span_bytes = "乙".encode("utf-8")
        span = AdmittedTextSpan(
            reference, 3, 6, hashlib.sha256(span_bytes).hexdigest(),
        )
        class Resolver:
            def resolve(self, ref):
                return SimpleNamespace(reference=ref, text=raw_text, ordinal=0)
        batches = list(_batches([span], Resolver(), max_seq_len=8,
                                batch_size=2, seed=1, epoch=0))
        self.assertEqual(batches[0][0].tolist(), encode_utf8_bytes("乙"))

    def test_multiple_spans_in_one_m1_chunk_resolve_the_chunk_once(self):
        raw_text = "甲乙丙"
        raw = raw_text.encode("utf-8")
        reference = EvidenceRef(
            document_id="doc-1", chunk_id="chunk-1",
            content_sha256=hashlib.sha256(raw).hexdigest(),
            byte_start=0, byte_end=len(raw), source_version="manifest-sha256:" + "a" * 64,
        )
        rows = [
            AdmittedTextSpan(reference, 0, 3, hashlib.sha256("甲".encode("utf-8")).hexdigest()),
            AdmittedTextSpan(reference, 3, 6, hashlib.sha256("乙".encode("utf-8")).hexdigest()),
        ]
        class Resolver:
            calls = 0
            def resolve(self, ref):
                self.calls += 1
                return SimpleNamespace(reference=ref, text=raw_text, ordinal=0)
        resolver = Resolver()
        batches = list(_batches(rows, resolver, max_seq_len=8,
                                batch_size=4, seed=1, epoch=0))
        self.assertEqual(resolver.calls, 1)
        self.assertEqual(batches[0].tolist(),
                         [encode_utf8_bytes("甲"), encode_utf8_bytes("乙")])

    def test_batch_rejects_a_changed_m2_span_digest(self):
        raw_text = "甲乙"
        raw = raw_text.encode("utf-8")
        reference = EvidenceRef(
            document_id="doc-1", chunk_id="chunk-1",
            content_sha256=hashlib.sha256(raw).hexdigest(),
            byte_start=0, byte_end=len(raw), source_version="manifest-sha256:" + "a" * 64,
        )
        span = AdmittedTextSpan(reference, 0, 3, "0" * 64)
        class Resolver:
            def resolve(self, ref):
                return SimpleNamespace(reference=ref, text=raw_text, ordinal=0)
        with self.assertRaisesRegex(ValueError, "digest changed"):
            list(_batches([span], Resolver(), max_seq_len=8,
                          batch_size=2, seed=1, epoch=0))


    def test_rights_gate_runs_before_m1_m2_admission_reads_source_text(self):
        from unittest.mock import patch
        calls = []

        def stop_at_m1_resolution(**kwargs):
            calls.append("m1_m2_resolution")
            raise RuntimeError("stop")

        with patch(
            "prototype.classiang_native_language_train._verify_rights_for_admission_file",
            side_effect=lambda **kwargs: calls.append(
                ("rights", kwargs.get("required_use"))
            ) or {
                "receipt_ids": [],
                "required_use": "native_language_model_training",
                "admission_file_sha256": "a" * 64,
                "rights_file_sha256": "b" * 64,
            },
        ), patch(
            "prototype.classiang_native_language_train._sha256_file",
            side_effect=lambda path: "a" * 64 if str(path) == "unused-admission.jsonl" else "b" * 64,
        ), patch(
            "prototype.classiang_native_language_train.graph_from_json",
            return_value=object(),
        ), patch(
            "prototype.classiang_native_language_train.labels_from_jsonl",
            return_value=[],
        ), patch(
            "prototype.classiang_native_language_train.build_examples_from_verified_admission",
            side_effect=stop_at_m1_resolution,
        ):
            with self.assertRaisesRegex(RuntimeError, "stop"):
                _load_admitted_text_spans(
                    graph_path="unused-graph.json", labels_path="unused-labels.jsonl",
                    admission_path="unused-admission.jsonl",
                    rights_receipts_path="unused-rights.jsonl",
                    m1_database="unused-m1.sqlite", split="train",
                    expected_admission_sha256="a" * 64,
                    expected_rights_sha256="b" * 64,
                )
        self.assertEqual(
            calls,
            [("rights", "native_language_model_training"), "m1_m2_resolution"],
        )

    def test_empty_text_and_single_token_rows_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "non-empty"):
            list(iter_token_windows("", max_seq_len=8))
        with self.assertRaisesRegex(ValueError, "at least two"):
            collate_token_windows([[1]])


if __name__ == "__main__":
    unittest.main()
