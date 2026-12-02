import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prototype.m19_ai_review_executor import ProviderReply
from prototype.m67_vision_transcription import (
    M67TranscriptionError,
    execute_m67_vision_transcription,
    load_m67_image_witness,
)


def m67_task(filename, payload):
    return {
        "task_id": "m67-p09-received-text",
        "digital_page_number": 9,
        "layer_id": "received_wenyan_base_text_candidate",
        "layer_type": "received_base_text",
        "page_image_local_file": filename,
        "page_image_sha256": hashlib.sha256(payload).hexdigest(),
        "page_image_size_bytes": len(payload),
    }


class FakeVisionProvider:
    def __init__(self, provider, model, invocation_id, result):
        self.provider = provider
        self.model = model
        self.invocation_id = invocation_id
        self.result = result
        self.payloads = []

    def complete_json(self, *, system_prompt, user_payload):
        self.payloads.append({"system_prompt": system_prompt, "user_payload": user_payload})
        return ProviderReply(
            provider=self.provider,
            model_id=self.model,
            invocation_id=self.invocation_id,
            created_at="2026-12-02T00:00:00Z",
            result=self.result,
        )


def transcription(text):
    return {"transcription": text, "unresolved": [], "notes": []}


def adjudication(text):
    unresolved = []
    if "□" in text:
        unresolved = [{
            "location": "third column, seventh glyph",
            "candidates": [],
            "reason": "the scan does not resolve this character clearly",
        }]
    return {
        "transcription": text,
        "unresolved": unresolved,
        "disagreements": ["one punctuation disagreement was resolved"],
        "notes": [],
    }


class M67VisionTranscriptionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.image_bytes = b"\xff\xd8\xff" + b"m67-page-image-test"
        (self.root / "page-9.jpg").write_bytes(self.image_bytes)
        self.task = m67_task("page-9.jpg", self.image_bytes)

    def tearDown(self):
        self.temp.cleanup()

    def test_load_pinned_image_witness_verifies_digest_size_and_root(self):
        witness = load_m67_image_witness(self.task, image_root=self.root)
        self.assertEqual(witness["sha256"], self.task["page_image_sha256"])
        self.assertTrue(witness["data_url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(
            base64.b64decode(witness["data_url"].split(",", 1)[1]),
            self.image_bytes,
        )

    def test_load_pinned_image_witness_rejects_digest_and_path_escape(self):
        bad_task = dict(self.task, page_image_sha256="0" * 64)
        with self.assertRaisesRegex(M67TranscriptionError, "SHA-256"):
            load_m67_image_witness(bad_task, image_root=self.root)
        escape = dict(self.task, page_image_local_file="../outside.jpg")
        with self.assertRaisesRegex(M67TranscriptionError, "escapes"):
            load_m67_image_witness(escape, image_root=self.root)

    def test_two_blind_transcriptions_and_separate_adjudication(self):
        a = FakeVisionProvider("deepseek", "deepseek-flash", "call-a", transcription("乾卦甲"))
        b = FakeVisionProvider("google", "gemini-3.6-flash", "call-b", transcription("乾卦乙"))
        judge = FakeVisionProvider(
            "deepseek", "deepseek-flash", "call-judge", adjudication("乾卦□")
        )
        result = execute_m67_vision_transcription(
            self.task, image_root=self.root, reviewer_a=a, reviewer_b=b, adjudicator=judge,
        )
        self.assertEqual(len(a.payloads), 1)
        self.assertEqual(len(b.payloads), 1)
        self.assertEqual(len(judge.payloads), 1)
        self.assertNotIn("乾卦乙", json.dumps(a.payloads[0]["user_payload"]))
        self.assertNotIn("乾卦甲", json.dumps(b.payloads[0]["user_payload"]))
        self.assertIn("乾卦甲", json.dumps(judge.payloads[0]["user_payload"]))
        self.assertIn("乾卦乙", json.dumps(judge.payloads[0]["user_payload"]))
        self.assertEqual(result["transcription_utf8"], "乾卦□")
        self.assertEqual(result["transcription_status"], "ai_adjudicated_candidate")
        self.assertFalse(result["m1_ingested"])
        self.assertFalse(result["m2_spans_verified"])
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])

    def test_duplicate_reviewer_identity_is_rejected(self):
        a = FakeVisionProvider("same", "same-model", "call-a", transcription("乾"))
        b = FakeVisionProvider("same", "same-model", "call-b", transcription("乾"))
        judge = FakeVisionProvider("judge", "judge-model", "call-judge", adjudication("乾"))
        with self.assertRaisesRegex(M67TranscriptionError, "distinct"):
            execute_m67_vision_transcription(
                self.task, image_root=self.root, reviewer_a=a, reviewer_b=b, adjudicator=judge,
            )

    def test_unresolved_characters_must_remain_explicit(self):
        a = FakeVisionProvider("a", "model-a", "call-a", {
            "transcription": "乾卦□", "unresolved": [], "notes": [],
        })
        b = FakeVisionProvider("b", "model-b", "call-b", transcription("乾卦"))
        judge = FakeVisionProvider("judge", "judge-model", "call-judge", adjudication("乾卦"))
        with self.assertRaisesRegex(M67TranscriptionError, "unresolved glyph record"):
            execute_m67_vision_transcription(
                self.task, image_root=self.root, reviewer_a=a, reviewer_b=b, adjudicator=judge,
            )


if __name__ == "__main__":
    unittest.main()
