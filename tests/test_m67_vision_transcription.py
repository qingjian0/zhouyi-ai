import base64
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prototype.m19_ai_review_executor import ProviderReply
from prototype.m67_vision_transcription import (
    M67InvocationJournal,
    M67TranscriptionError,
    _read_m67_output,
    _validate_m67_output_journal_bindings,
    _validate_transcription_result,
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


def _validate_simple_test_result(value):
    if not isinstance(value, dict) or set(value) != {"transcription", "unresolved", "notes"}:
        raise ValueError("invalid test transcription result")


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
        self.assertNotIn("blind_transcriptions", a.payloads[0]["user_payload"])
        self.assertNotIn("blind_transcriptions", b.payloads[0]["user_payload"])
        adjudicated_drafts = judge.payloads[0]["user_payload"]["blind_transcriptions"]
        self.assertEqual(adjudicated_drafts["reviewer_a"]["transcription"], "乾卦甲")
        self.assertEqual(adjudicated_drafts["reviewer_b"]["transcription"], "乾卦乙")
        self.assertEqual(result["transcription_utf8"], "乾卦□")
        self.assertEqual(result["transcription_status"], "ai_adjudicated_candidate")
        self.assertFalse(result["m1_ingested"])
        self.assertFalse(result["m2_spans_verified"])
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])

    def test_invocation_journal_resumes_all_three_validated_calls_without_rebilling(self):
        journal_path = self.root / "m67-invocations.jsonl"
        manifest_sha = hashlib.sha256(b"pinned-manifest").hexdigest()
        journal = M67InvocationJournal(
            path=journal_path,
            manifest_sha256=manifest_sha,
            task_rows=[self.task],
            resume=False,
        )
        a = FakeVisionProvider("deepseek", "deepseek-flash", "resume-a", transcription("乾卦甲"))
        b = FakeVisionProvider("google", "gemini-3.6-flash", "resume-b", transcription("乾卦乙"))
        judge = FakeVisionProvider("deepseek", "deepseek-flash", "resume-judge", adjudication("乾卦□"))
        first = execute_m67_vision_transcription(
            self.task, image_root=self.root, reviewer_a=a, reviewer_b=b,
            adjudicator=judge, invocation_journal=journal,
        )
        self.assertEqual(journal.checkpoint_count, 3)
        self.assertEqual((len(a.payloads), len(b.payloads), len(judge.payloads)), (1, 1, 1))

        restored_journal = M67InvocationJournal(
            path=journal_path,
            manifest_sha256=manifest_sha,
            task_rows=[self.task],
            resume=True,
        )
        a2 = FakeVisionProvider("deepseek", "deepseek-flash", "unused-a", transcription("不应再次调用"))
        b2 = FakeVisionProvider("google", "gemini-3.6-flash", "unused-b", transcription("不应再次调用"))
        judge2 = FakeVisionProvider("deepseek", "deepseek-flash", "unused-judge", adjudication("不应再次调用"))
        second = execute_m67_vision_transcription(
            self.task, image_root=self.root, reviewer_a=a2, reviewer_b=b2,
            adjudicator=judge2, invocation_journal=restored_journal,
        )
        self.assertEqual((len(a2.payloads), len(b2.payloads), len(judge2.payloads)), (0, 0, 0))
        self.assertEqual(second["transcription_sha256"], first["transcription_sha256"])

    def test_invocation_journal_rejects_tampered_checkpoint(self):
        journal_path = self.root / "m67-invocations.jsonl"
        manifest_sha = hashlib.sha256(b"pinned-manifest").hexdigest()
        journal = M67InvocationJournal(
            path=journal_path, manifest_sha256=manifest_sha,
            task_rows=[self.task], resume=False,
        )
        provider = FakeVisionProvider("deepseek", "deepseek-flash", "tamper-call", transcription("乾"))
        witness = load_m67_image_witness(self.task, image_root=self.root)
        payload = {
            "task_id": self.task["task_id"],
            "page_image_witness": {
                "witness_id": witness["witness_id"],
                "sha256": witness["sha256"],
                "media_type": witness["media_type"],
            },
            "m19_vision_images": [witness],
        }
        journal.invoke(
            task=self.task, role="reviewer_a", provider=provider,
            system_prompt="transcribe", user_payload=payload,
            result_validator=lambda value: _validate_simple_test_result(value),
        )
        record = json.loads(journal_path.read_text(encoding="utf-8"))
        record["result"]["transcription"] = "坤"
        journal_path.write_text(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
        with self.assertRaisesRegex(M67TranscriptionError, "record digest mismatch"):
            M67InvocationJournal(
                path=journal_path, manifest_sha256=manifest_sha,
                task_rows=[self.task], resume=True,
            )

    def test_invocation_journal_input_digest_matches_result_audit(self):
        journal_path = self.root / "m67-input-digest.jsonl"
        manifest_sha = hashlib.sha256(b"pinned-manifest").hexdigest()
        journal = M67InvocationJournal(
            path=journal_path, manifest_sha256=manifest_sha,
            task_rows=[self.task], resume=False,
        )
        a = FakeVisionProvider("deepseek", "deepseek-flash", "input-a", transcription("乾"))
        b = FakeVisionProvider("google", "gemini-3.6-flash", "input-b", transcription("坤"))
        judge = FakeVisionProvider("deepseek", "deepseek-flash", "input-judge", adjudication("乾□"))
        result = execute_m67_vision_transcription(
            self.task, image_root=self.root, reviewer_a=a, reviewer_b=b,
            adjudicator=judge, invocation_journal=journal,
        )
        for role in ("reviewer_a", "reviewer_b", "adjudicator"):
            self.assertEqual(
                result[role]["audit"]["input_sha256"],
                journal.records[(self.task["task_id"], role)]["input_sha256"],
            )


    def test_provider_response_is_checkpointed_before_transcription_schema_validation(self):
        journal_path = self.root / "m67-invalid-schema.jsonl"
        manifest_sha = hashlib.sha256(b"pinned-manifest").hexdigest()
        journal = M67InvocationJournal(
            path=journal_path, manifest_sha256=manifest_sha,
            task_rows=[self.task], resume=False,
        )
        witness = load_m67_image_witness(self.task, image_root=self.root)
        payload = {
            "task_id": self.task["task_id"],
            "page_image_witness": {
                "witness_id": witness["witness_id"],
                "sha256": witness["sha256"],
                "media_type": witness["media_type"],
            },
            "m19_vision_images": [witness],
        }
        malformed = FakeVisionProvider(
            "deepseek", "deepseek-flash", "schema-invalid-call",
            {"transcription": "乾", "unresolved": []},
        )
        with self.assertRaisesRegex(M67TranscriptionError, "invalid transcription result schema"):
            journal.invoke(
                task=self.task, role="reviewer_a", provider=malformed,
                system_prompt="transcribe", user_payload=payload,
                result_validator=_validate_transcription_result,
            )
        self.assertEqual(journal.checkpoint_count, 1)
        self.assertEqual(len(malformed.payloads), 1)

        restored = M67InvocationJournal(
            path=journal_path, manifest_sha256=manifest_sha,
            task_rows=[self.task], resume=True,
        )
        retry_provider = FakeVisionProvider(
            "deepseek", "deepseek-flash", "must-not-be-called",
            transcription("不应重新请求"),
        )
        with self.assertRaisesRegex(M67TranscriptionError, "invalid transcription result schema"):
            restored.invoke(
                task=self.task, role="reviewer_a", provider=retry_provider,
                system_prompt="transcribe", user_payload=payload,
                result_validator=_validate_transcription_result,
            )
        self.assertEqual((len(retry_provider.payloads), restored.checkpoint_count), (0, 1))

    def test_candidate_text_must_match_checkpointed_adjudicator_result(self):
        journal_path = self.root / "m67-output-binding.jsonl"
        journal = M67InvocationJournal(
            path=journal_path,
            manifest_sha256=hashlib.sha256(b"pinned-manifest").hexdigest(),
            task_rows=[self.task],
            resume=False,
        )
        a = FakeVisionProvider("deepseek", "deepseek-flash", "bind-a", transcription("乾甲"))
        b = FakeVisionProvider("google", "gemini-3.6-flash", "bind-b", transcription("乾乙"))
        judge = FakeVisionProvider(
            "deepseek", "deepseek-flash", "bind-judge", adjudication("乾□")
        )
        candidate = execute_m67_vision_transcription(
            self.task, image_root=self.root, reviewer_a=a, reviewer_b=b,
            adjudicator=judge, invocation_journal=journal,
        )
        self.assertEqual(
            candidate["transcription_utf8"],
            candidate["adjudicator"]["result"]["transcription"],
        )
        tampered = dict(candidate)
        tampered["transcription_utf8"] = "乾坤"
        tampered["transcription_sha256"] = hashlib.sha256("乾坤".encode("utf-8")).hexdigest()
        with self.assertRaisesRegex(M67TranscriptionError, "differs from the adjudicator"):
            _validate_m67_output_journal_bindings(
                {self.task["task_id"]: tampered}, journal,
            )


    def test_resume_output_rejects_source_or_rights_overclaims(self):
        from prototype.m67_vision_transcription import SCHEMA_VERSION

        task_metadata = {
            "task_id": self.task["task_id"],
            "digital_page_number": self.task["digital_page_number"],
            "layer_id": self.task["layer_id"],
            "layer_type": self.task["layer_type"],
        }
        row = {
            "schema_version": SCHEMA_VERSION,
            "task": task_metadata,
            "witness": {
                "page_image_sha256": self.task["page_image_sha256"],
                "page_image_size_bytes": self.task["page_image_size_bytes"],
                "page_image_local_file": self.task["page_image_local_file"],
            },
            "reviewer_a": {"audit": {}},
            "reviewer_b": {"audit": {}},
            "adjudicator": {"audit": {}},
            "transcription_utf8": "乾",
            "transcription_sha256": hashlib.sha256("乾".encode("utf-8")).hexdigest(),
            "transcription_status": "ai_adjudicated_candidate",
            "source_status": "unverified_transcription",
            "transcription_rights_status": "not_yet_reviewed",
            "m1_ingested": False,
            "m2_spans_verified": False,
            "gold_admitted": False,
            "training_eligible": False,
        }
        output_path = self.root / "m67-resume-output.jsonl"
        for field, invalid_value in (
            ("source_status", "source_verified"),
            ("transcription_rights_status", "authorized"),
        ):
            with self.subTest(field=field):
                tampered = dict(row)
                tampered[field] = invalid_value
                output_path.write_text(
                    json.dumps(tampered, ensure_ascii=False, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(M67TranscriptionError, "source verification, rights clearance"):
                    _read_m67_output(
                        output_path, {self.task["task_id"]: self.task},
                    )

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
