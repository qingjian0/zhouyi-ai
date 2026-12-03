import base64
import hashlib
import io
import json
import urllib.error
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import patch

from prototype.m19_ai_review_executor import (
    M19ProviderError,
    M19QueueError,
    OpenAICompatibleChatProvider,
    ProviderReply,
    execute_jsonl_queue,
    execute_m19_candidate_review,
    _packet_from_json,
    _m1_reference_manifest,
    m19_packet_sha256,
)
from prototype.yixiang_annotation_adjudication import (
    ReviewStatus,
    assess_review_packet,
)


def _read_test_jsonl(path):
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def queue_row():
    source_text = "道可道，非常道；名可名，非常名。"
    source_digest = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    source_bytes = len(source_text.encode("utf-8"))
    return {
        "schema_version": "classical-16-m19-review-task-v1",
        "case_id": "classical16:laozi:KR5c0057_001",
        "work_id": "laozi",
        "work_title": "老子（道德经）",
        "source_family": "laozi-received-candidate",
        "upstream_commit": "b28fab8f54b0e3ec3ca97cc2baa8caecfe71259f",
        "upstream_url": "https://example.test/ect-krp",
        "upstream_source_path": "jsonl/KR5c0057.jsonl",
        "license_id": "CC0-1.0",
        "textual_layer_candidate": "received-text",
        "layer_status": "candidate_layer_unreviewed",
        "source_review_warnings": ["edition_witness_page_locators_missing"],
        "upstream_record_id": "KR5c0057_001",
        "locator_candidate": "道经第一章",
        "text": source_text,
        "text_sha256": source_digest,
        "utf8_bytes": source_bytes,
        "m1_record_span": {
            "document_id": "doc-laozi",
            "byte_start": 0,
            "byte_end": source_bytes,
            "span_sha256": source_digest,
        },
        "m1_evidence_refs": [{
            "document_id": "doc-laozi",
            "chunk_id": "chunk-laozi-1",
            "content_sha256": "b" * 64,
            "byte_start": 0,
            "byte_end": 4096,
            "source_version": "manifest-sha256:" + "c" * 64,
        }],
        "m19_packet": {
            "case_id": "classical16:laozi:KR5c0057_001",
            "claim_kind": "pending_claim_extraction",
            "independence_group": "work:laozi",
            "source": {
                "source_status": "unverified_transcription",
                "work_id": "laozi",
                "edition_id": "pending-edition:laozi:b28fab8",
                "witness_id": "jsonl/KR5c0057.jsonl",
                "locator": "道经第一章",
                "transcription": source_text,
                "verification_refs": [],
                "verified_by": [],
                "verification_note": "候选文本，版本与见证尚未认证。",
            },
            "annotations": [],
            "adjudication": None,
        },
        "m19_assessment": {
            "status": "source_unverified",
            "reviewer_ids": [],
            "disagreement_fields": [],
            "blockers": ["source_not_verified", "fewer_than_two_independent_ai_reviewers"],
            "gold_eligible": False,
        },
        "gold_admitted": False,
        "training_eligible": False,
    }


def primary_result(evidence_ref):
    return {
        "decision": "accept",
        "claim": "本章以道与名的可言说性区分常道、常名。",
        "text_layer": "received_base_text_candidate",
        "shared_basis": ["恒常性与言说命名之区分"],
        "non_shared_basis": [],
        "scope_conditions": ["仅针对当前传世本候选文字"],
        "required_invariants": ["不得把后世注文写入经文层"],
        "known_counterexamples": ["异本与古注可能改变断句和解释"],
        "causal_status": "symbolic",
        "evidence_refs": [evidence_ref],
        "rationale": "该判断限于所给候选文字，尚不能替代版本与见证核验。",
    }


def adjudication_result(evidence_ref):
    return {
        "decision": "conditional",
        "rationale": "两份盲审均支持有限的文本结构判断，但传世本来源身份和文字层仍待核验，因此保留条件性结论。",
        "evidence_refs": [evidence_ref],
        "claim": "本章以道与名的可言说性区分常道、常名。",
        "text_layer": "received_base_text_candidate",
        "relation_families": ["symbolic_normative", "structural"],
        "shared_basis": ["恒常性与言说命名之区分"],
        "non_shared_basis": [],
        "scope_conditions": ["仅针对当前传世本候选文字"],
        "required_invariants": ["不得把后世注文写入经文层"],
        "known_counterexamples": ["异本与古注可能改变断句和解释"],
        "causal_status": "symbolic",
        "ordered_relation_ids": [],
        "order_evidence_refs": [],
        "annotation_schema_version": 1,
    }


def write_input_queue(directory, row_or_rows):
    rows = row_or_rows if isinstance(row_or_rows, list) else [row_or_rows]
    source = Path(directory) / "cc0.jsonl"
    raw = "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in rows
    ).encode("utf-8")
    source.write_bytes(raw)
    work_ids = sorted({row["work_id"] for row in rows})
    count = len(rows)
    manifest = {
        "schema_version": "classical-16-m19-review-queue-manifest-v1",
        "queue_id": "zhouyi-ai.classical-16-m19-review-queue-v1",
        "status": "pending_ai_review_and_source_verification_not_gold",
        "files": {
            "cc0.jsonl": {
                "license_id": "CC0-1.0",
                "record_count": count,
                "sha256": hashlib.sha256(raw).hexdigest(),
                "utf8_bytes": len(raw),
                "work_ids": work_ids,
            },
        },
        "license_cohorts": {
            "CC0-1.0": {
                "file": "cc0.jsonl",
                "record_count": count,
                "work_count": len(work_ids),
                "work_ids": work_ids,
            },
        },
        "record_count": count,
        "m1_verified_record_count": count,
        "m19_pending_packet_count": count,
        "ai_reviews_completed": 0,
        "ai_adjudicated_records": 0,
        "gold_admitted": 0,
        "training_eligible": 0,
        "policy": {
            "candidate_text_is_not_edition_verified": True,
            "source_verification_remains_required": True,
            "source_rights_authorization_remains_separate": True,
        },
    }
    manifest_path = Path(directory) / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False), encoding="utf-8",
    )
    return source, manifest_path


class FakeProvider:
    def __init__(
        self, *, duplicate_invocation_ids=False, invalid_evidence=False,
        same_model_for_reviewers=False,
    ):
        self.calls = []
        self.duplicate_invocation_ids = duplicate_invocation_ids
        self.invalid_evidence = invalid_evidence
        self.same_model_for_reviewers = same_model_for_reviewers

    def complete_json(self, *, system_prompt, user_payload):
        index = len(self.calls)
        self.calls.append({
            "system_prompt": system_prompt,
            "user_payload": user_payload,
        })
        m1_refs = user_payload["m1_byte_evidence_references"]
        evidence_ref = m1_refs[0]["reference_id"]
        if self.invalid_evidence:
            evidence_ref = "m1:invented-reference"
        result = (
            adjudication_result(evidence_ref)
            if "adjudicator" in system_prompt.lower()
            else primary_result(evidence_ref)
        )
        invocation_id = "call-1" if self.duplicate_invocation_ids else "call-" + str(index + 1)
        model_ids = (
            ["test-model-a", "test-model-a", "test-model-adjudicator"]
            if self.same_model_for_reviewers
            else ["test-model-a", "test-model-b", "test-model-adjudicator"]
        )
        return ProviderReply(
            provider="test-provider",
            model_id=model_ids[min(index, len(model_ids) - 1)],
            invocation_id=invocation_id,
            created_at="2026-12-01T10:00:00Z",
            result=result,
        )


class ConcurrentState:
    def __init__(self):
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0


class ConcurrentFakeProvider:
    def __init__(self, model_id, state):
        self.provider = "test-provider"
        self.model = model_id
        self.state = state
        self._lock = threading.Lock()
        self.calls = 0

    def complete_json(self, *, system_prompt, user_payload):
        with self._lock:
            self.calls += 1
            index = self.calls
        with self.state.lock:
            self.state.active += 1
            self.state.max_active = max(self.state.max_active, self.state.active)
        try:
            time.sleep(0.05)
            evidence_ref = user_payload["m1_byte_evidence_references"][0]["reference_id"]
            result = (
                adjudication_result(evidence_ref)
                if "adjudicator" in system_prompt.lower()
                else primary_result(evidence_ref)
            )
            return ProviderReply(
                provider=self.provider, model_id=self.model,
                invocation_id=f"{self.model}-{index}",
                created_at="2026-12-03T09:30:00Z", result=result,
            )
        finally:
            with self.state.lock:
                self.state.active -= 1


class M19AIReviewExecutorTests(unittest.TestCase):
    def test_runs_two_blind_reviews_and_one_separate_adjudication(self):
        row = queue_row()
        provider = FakeProvider()
        result = execute_m19_candidate_review(row, provider)

        self.assertEqual(len(provider.calls), 3)
        self.assertEqual(
            provider.calls[0]["user_payload"],
            provider.calls[1]["user_payload"],
        )
        self.assertNotIn(
            "primary_ai_reviews",
            provider.calls[0]["user_payload"],
        )
        self.assertNotIn(
            "primary_ai_reviews",
            provider.calls[1]["user_payload"],
        )
        self.assertEqual(
            len(provider.calls[2]["user_payload"]["primary_ai_reviews"]),
            2,
        )

        packet = result["m19_packet"]
        self.assertEqual(len(packet["annotations"]), 2)
        self.assertIsNotNone(packet["adjudication"])
        self.assertEqual(
            result["m19_assessment"]["status"],
            ReviewStatus.SOURCE_UNVERIFIED.value,
        )
        self.assertIn("source_not_verified", result["m19_assessment"]["blockers"])
        self.assertFalse(result["m19_assessment"]["gold_eligible"])
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])
        self.assertEqual(
            result["ai_review_execution"]["status"],
            "completed_candidate_content_review",
        )
        self.assertEqual(
            len(result["ai_review_execution"]["primary_reviews"]),
            2,
        )
        self.assertNotEqual(
            result["ai_review_execution"]["primary_reviews"][0]["invocation_id"],
            result["ai_review_execution"]["primary_reviews"][1]["invocation_id"],
        )
        self.assertNotEqual(
            result["ai_review_execution"]["adjudicator"]["invocation_id"],
            result["ai_review_execution"]["primary_reviews"][0]["invocation_id"],
        )

    def test_pending_claim_extraction_is_not_replaced_by_provenance_review(self):
        provider = FakeProvider()
        execute_m19_candidate_review(queue_row(), provider)
        first, second, adjudicator = provider.calls
        protocol = first["user_payload"]["review_protocol"]
        self.assertTrue(protocol["claim_extraction_mode"])
        self.assertIn("substantive proposition", protocol["claim_extraction_instruction"])
        for call in (first, second):
            prompt = call["system_prompt"]
            self.assertIn("perform actual claim extraction", prompt)
            self.assertIn("not describe the packet", prompt)
            self.assertIn("source and rights gates are separate", prompt)
        adjudication_prompt = adjudicator["system_prompt"]
        self.assertIn("actual minimal substantive proposition", adjudication_prompt)
        self.assertIn("never source verification or training permission", adjudication_prompt)

    def test_primary_review_payloads_do_not_receive_each_others_outputs(self):
        provider = FakeProvider()
        execute_m19_candidate_review(queue_row(), provider)
        first, second, adjudicator = provider.calls
        self.assertEqual(first["user_payload"], second["user_payload"])
        self.assertNotIn("primary_ai_reviews", first["user_payload"])
        self.assertIn("primary_ai_reviews", adjudicator["user_payload"])

    def test_rejects_provider_reusing_invocation_id(self):
        with self.assertRaisesRegex(M19ProviderError, "reused"):
            execute_m19_candidate_review(
                queue_row(),
                FakeProvider(duplicate_invocation_ids=True),
            )

    def test_rejects_same_primary_provider_model_identity(self):
        with self.assertRaisesRegex(M19ProviderError, "distinct provider/model"):
            execute_m19_candidate_review(
                queue_row(),
                FakeProvider(same_model_for_reviewers=True),
            )

    def test_rejects_evidence_references_not_in_m1_allowlist(self):
        with self.assertRaisesRegex(M19QueueError, "outside the supplied M1"):
            execute_m19_candidate_review(
                queue_row(),
                FakeProvider(invalid_evidence=True),
            )

    def test_rejects_tampered_queue_text_before_provider_call(self):
        row = queue_row()
        row["text"] = "被篡改的候选文本"
        provider = FakeProvider()
        with self.assertRaisesRegex(M19QueueError, "SHA-256"):
            execute_m19_candidate_review(row, provider)
        self.assertEqual(provider.calls, [])

    def test_rejects_m1_reference_gap_before_provider_call(self):
        row = queue_row()
        row["m1_evidence_refs"][0]["byte_start"] = 5
        provider = FakeProvider()
        with self.assertRaisesRegex(M19QueueError, "contiguously cover"):
            execute_m19_candidate_review(row, provider)
        self.assertEqual(provider.calls, [])

    def test_does_not_overwrite_existing_packet_annotations(self):
        row = queue_row()
        reviewed = execute_m19_candidate_review(row, FakeProvider())
        row["m19_packet"] = reviewed["m19_packet"]
        with self.assertRaisesRegex(M19QueueError, "refusing to overwrite"):
            execute_m19_candidate_review(row, FakeProvider())

    def test_jsonl_execution_is_license_cohort_scoped_and_resumable(self):
        row = queue_row()
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, row)
            output = Path(directory) / "reviewed.jsonl"
            first = execute_jsonl_queue(
                input_path=source, output_path=output, manifest_path=manifest,
                provider=provider, limit=1,
            )
            self.assertEqual(first["completed_this_run"], 1)
            self.assertEqual(first["remaining_records"], 0)
            self.assertEqual(len(provider.calls), 3)

            with self.assertRaises(FileExistsError):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=provider,
                )

            resumed = execute_jsonl_queue(
                input_path=source, output_path=output, manifest_path=manifest,
                provider=provider, resume=True,
            )
            self.assertEqual(resumed["already_completed"], 1)
            self.assertEqual(resumed["completed_this_run"], 0)
            self.assertEqual(len(provider.calls), 3)

    def test_resume_rejects_completed_output_with_tampered_queue_fields(self):
        row = queue_row()
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, row)
            output = Path(directory) / "reviewed.jsonl"
            execute_jsonl_queue(
                input_path=source, output_path=output, manifest_path=manifest,
                provider=provider, limit=1,
            )
            output_row = _read_test_jsonl(output)[0]
            output_row["text"] = "tampered queue text while retaining claimed task digest"
            output.write_text(
                json.dumps(output_row, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            resume_provider = FakeProvider()
            with self.assertRaisesRegex(M19QueueError, "queue field differs from pinned input: text"):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=resume_provider, limit=1, resume=True,
                )
            self.assertEqual(resume_provider.calls, [])

    def test_resume_rejects_completed_output_not_bound_to_invocation_journal(self):
        row = queue_row()
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, row)
            output = Path(directory) / "reviewed.jsonl"
            execute_jsonl_queue(
                input_path=source, output_path=output, manifest_path=manifest,
                provider=provider, limit=1,
            )
            output_row = _read_test_jsonl(output)[0]
            output_row["ai_review_execution"]["primary_reviews"][0]["invocation_id"] = (
                "tampered-invocation-id"
            )
            output.write_text(
                json.dumps(output_row, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

            resume_provider = FakeProvider()
            with self.assertRaisesRegex(M19QueueError, "completed output invocation sidecar does not match its journal checkpoint"):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=resume_provider, limit=1, resume=True,
                )
            self.assertEqual(resume_provider.calls, [])

    def test_interrupted_task_resumes_from_per_invocation_checkpoints(self):
        class FailOnceDuringAdjudication(FakeProvider):
            def __init__(self):
                super().__init__()
                self.fail_once = True

            def complete_json(self, *, system_prompt, user_payload):
                if "adjudicator" in system_prompt.lower() and self.fail_once:
                    self.fail_once = False
                    raise M19ProviderError("simulated interruption before adjudicator response")
                return super().complete_json(
                    system_prompt=system_prompt,
                    user_payload=user_payload,
                )

        row = queue_row()
        provider = FailOnceDuringAdjudication()
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, row)
            output = Path(directory) / "reviewed.jsonl"
            journal = Path(str(output) + ".invocations.jsonl")
            with self.assertRaisesRegex(M19ProviderError, "simulated interruption"):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=provider, limit=1,
                )
            self.assertEqual(len(provider.calls), 2)
            self.assertFalse(output.exists())
            self.assertTrue(journal.is_file())
            self.assertEqual(len(journal.read_text(encoding="utf-8").splitlines()), 2)
            self.assertFalse(Path(str(output) + ".lock").exists())

            resumed = execute_jsonl_queue(
                input_path=source, output_path=output, manifest_path=manifest,
                provider=provider, limit=1, resume=True,
            )
            self.assertEqual(len(provider.calls), 3)
            self.assertEqual(resumed["completed_this_run"], 1)
            self.assertEqual(resumed["invocation_checkpoints"], 3)
            self.assertEqual(len(journal.read_text(encoding="utf-8").splitlines()), 3)
            output_row = _read_test_jsonl(output)[0]
            self.assertEqual(
                [item["invocation_id"] for item in output_row["ai_review_execution"]["primary_reviews"]],
                ["call-1", "call-2"],
            )
            self.assertEqual(
                output_row["ai_review_execution"]["adjudicator"]["invocation_id"],
                "call-3",
            )

    def test_tampered_invocation_journal_fails_before_provider_call(self):
        row = queue_row()
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, row)
            output = Path(directory) / "reviewed.jsonl"
            journal = Path(str(output) + ".invocations.jsonl")

            class FailAdjudicator(FakeProvider):
                def complete_json(self, *, system_prompt, user_payload):
                    if "adjudicator" in system_prompt.lower():
                        raise M19ProviderError("stop after two reviews")
                    return super().complete_json(
                        system_prompt=system_prompt, user_payload=user_payload,
                    )

            interrupted = FailAdjudicator()
            with self.assertRaisesRegex(M19ProviderError, "stop after two"):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=interrupted, limit=1,
                )
            lines = journal.read_text(encoding="utf-8").splitlines()
            value = json.loads(lines[0])
            value["result"]["claim"] = "tampered"
            lines[0] = json.dumps(value, ensure_ascii=False)
            journal.write_text("\n".join(lines) + "\n", encoding="utf-8")

            fresh_provider = FakeProvider()
            with self.assertRaisesRegex(M19QueueError, "record digest mismatch"):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=fresh_provider, limit=1, resume=True,
                )
            self.assertEqual(fresh_provider.calls, [])

    def test_exclusive_output_lock_blocks_parallel_writer(self):
        row = queue_row()
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, row)
            output = Path(directory) / "reviewed.jsonl"
            lock = Path(str(output) + ".lock")
            lock.write_text(
                json.dumps({"pid": 999999, "created_at": "stale"}),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(FileExistsError, "locked by another process"):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=provider, limit=1,
                )
            self.assertEqual(provider.calls, [])
            self.assertTrue(lock.exists())

    def test_resume_rejects_changed_queue_task_digest(self):
        row = queue_row()
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, row)
            output = Path(directory) / "reviewed.jsonl"
            execute_jsonl_queue(
                input_path=source, output_path=output, manifest_path=manifest,
                provider=provider,
            )
            changed = dict(row)
            changed["text"] = "被更改的源文本"
            write_input_queue(directory, changed)
            with self.assertRaisesRegex(M19QueueError, "queue field differs from pinned input: text"):
                execute_jsonl_queue(
                    input_path=source, output_path=output, manifest_path=manifest,
                    provider=provider, resume=True,
                )


class OpenAICompatibleProviderTests(unittest.TestCase):
    def test_environment_requires_secret_without_storing_it(self):
        with patch.dict("os.environ", {
            "M19_AI_REVIEWER_A_MODEL": "reviewer-a-model",
        }, clear=True):
            with self.assertRaisesRegex(ValueError, "M19_AI_REVIEWER_A_API_KEY"):
                OpenAICompatibleChatProvider.from_environment("REVIEWER_A")

    def test_environment_builds_role_specific_model_profiles(self):
        with patch.dict("os.environ", {
            "M19_AI_API_KEY": "shared-test-key",
            "M19_AI_REVIEWER_A_MODEL": "model-a",
            "M19_AI_REVIEWER_B_MODEL": "model-b",
            "M19_AI_ADJUDICATOR_MODEL": "model-judge",
            "M19_AI_MAX_OUTPUT_TOKENS": "256",
            "M19_AI_THINKING_MODE": "disabled",
        }, clear=True):
            a = OpenAICompatibleChatProvider.from_environment("REVIEWER_A")
            b = OpenAICompatibleChatProvider.from_environment("REVIEWER_B")
            judge = OpenAICompatibleChatProvider.from_environment("ADJUDICATOR")
        self.assertEqual((a.model, b.model, judge.model), ("model-a", "model-b", "model-judge"))
        self.assertEqual((a.max_output_tokens, b.max_output_tokens, judge.max_output_tokens), (256, 256, 256))
        self.assertEqual((a.thinking_mode, b.thinking_mode, judge.thinking_mode), ("disabled", "disabled", "disabled"))
        self.assertEqual(a.base_url, b.base_url)
        self.assertEqual(a.provider, b.provider)

    def test_http_adapter_applies_explicit_max_output_token_bound(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "id": "chatcmpl-bounded",
                    "model": "test-model-snapshot",
                    "created": 1796120000,
                    "choices": [{"message": {"content": json.dumps({"decision": "abstain"})}}],
                }).encode("utf-8")

        with patch(
            "prototype.m19_ai_review_executor.urllib.request.urlopen",
            return_value=FakeResponse(),
        ) as opener:
            provider = OpenAICompatibleChatProvider(
                api_key="test-secret",
                model="test-model",
                base_url="https://api.example.test/v1",
                max_output_tokens=256,
            )
            provider.complete_json(system_prompt="return JSON", user_payload={"case_id": "case-1"})
        request_body = json.loads(opener.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(request_body["max_tokens"], 256)

    def test_http_adapter_explicitly_disables_thinking_when_configured(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "id": "chatcmpl-thinking-disabled",
                    "model": "deepseek-flash",
                    "created": 1796120000,
                    "choices": [{"message": {"content": json.dumps({"decision": "abstain"})}}],
                }).encode("utf-8")

        with patch(
            "prototype.m19_ai_review_executor.urllib.request.urlopen",
            return_value=FakeResponse(),
        ) as opener:
            provider = OpenAICompatibleChatProvider(
                api_key="test-secret",
                model="deepseek-flash",
                base_url="https://api.deepseek.com/v1",
                max_output_tokens=768,
                thinking_mode="disabled",
            )
            provider.complete_json(system_prompt='return strict json, e.g. {"decision":"abstain"}', user_payload={"case_id": "case-1"})
        body = json.loads(opener.call_args.args[0].data.decode("utf-8"))
        self.assertEqual(body["thinking"], {"type": "disabled"})
        self.assertEqual(body["max_tokens"], 768)
        self.assertEqual(body["response_format"], {"type": "json_object"})

    def test_http_adapter_reports_blank_json_with_finish_reason_and_usage(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "id": "chatcmpl-blank",
                    "model": "deepseek-flash",
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": "   "},
                    }],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 32, "total_tokens": 152},
                }).encode("utf-8")

        with patch(
            "prototype.m19_ai_review_executor.urllib.request.urlopen",
            return_value=FakeResponse(),
        ):
            provider = OpenAICompatibleChatProvider(
                api_key="test-secret",
                model="deepseek-flash",
                base_url="https://api.deepseek.com/v1",
                thinking_mode="disabled",
            )
            with self.assertRaisesRegex(M19ProviderError, "finish_reason=stop.*content_chars=3") as context:
                provider.complete_json(system_prompt='return json', user_payload={"case_id": "case-1"})
        self.assertEqual(context.exception.invocation_id, "chatcmpl-blank")
        self.assertEqual(context.exception.model_id, "deepseek-flash")
        self.assertEqual(context.exception.usage, {
            "prompt_tokens": 120, "completion_tokens": 32, "total_tokens": 152,
        })

    def test_http_adapter_sends_json_mode_and_returns_provider_invocation_id(self):
        class FakeResponse:
            def __init__(self, value):
                self.value = value

            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps(self.value).encode("utf-8")

        response = FakeResponse({
            "id": "chatcmpl-123",
            "model": "test-model-snapshot",
            "created": 1796120000,
            "choices": [{
                "message": {
                    "content": json.dumps({"decision": "abstain"}),
                },
            }],
        })
        with patch(
            "prototype.m19_ai_review_executor.urllib.request.urlopen",
            return_value=response,
        ) as opener:
            provider = OpenAICompatibleChatProvider(
                api_key="test-secret",
                model="test-model",
                base_url="https://api.example.test/v1",
            )
            reply = provider.complete_json(
                system_prompt="return JSON",
                user_payload={"case_id": "case-1"},
            )
        request = opener.call_args.args[0]
        request_body = json.loads(request.data.decode("utf-8"))
        self.assertEqual(reply.invocation_id, "chatcmpl-123")
        self.assertEqual(reply.model_id, "test-model-snapshot")
        self.assertEqual(reply.result, {"decision": "abstain"})
        self.assertEqual(
            request.get_header("Authorization"),
            "Bearer test-secret",
        )
        self.assertEqual(
            request_body["response_format"],
            {"type": "json_object"},
        )
        self.assertNotIn("test-secret", json.dumps(reply.__dict__))

    def test_http_adapter_sends_sha256_verified_inline_vision_image_blocks(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "id": "chatcmpl-vision-1",
                    "model": "vision-model-snapshot",
                    "created": 1796120000,
                    "choices": [{"message": {"content": json.dumps({"decision": "abstain"})}}],
                }).encode("utf-8")

        image_bytes = b"\xff\xd8\xff" + b"m67-pinned-jpeg-bytes"
        image_digest = hashlib.sha256(image_bytes).hexdigest()
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")
        with patch(
            "prototype.m19_ai_review_executor.urllib.request.urlopen",
            return_value=FakeResponse(),
        ) as opener:
            provider = OpenAICompatibleChatProvider(
                api_key="vision-test-key",
                model="vision-model",
                base_url="https://api.example.test/v1",
            )
            reply = provider.complete_json(
                system_prompt="inspect the pinned witness and return JSON",
                user_payload={
                    "case_id": "m67-page-9",
                    "vision_witnesses": [{"witness_id": "p09", "sha256": image_digest}],
                    "m19_vision_images": [{
                        "witness_id": "p09",
                        "sha256": image_digest,
                        "media_type": "image/jpeg",
                        "data_url": data_url,
                    }],
                },
            )
        request_body = json.loads(opener.call_args.args[0].data.decode("utf-8"))
        user_content = request_body["messages"][1]["content"]
        self.assertEqual(reply.invocation_id, "chatcmpl-vision-1")
        self.assertIsInstance(user_content, list)
        self.assertEqual(user_content[0]["type"], "text")
        self.assertIn("p09", user_content[0]["text"])
        self.assertNotIn("data:image", user_content[0]["text"])
        self.assertEqual(user_content[1], {
            "type": "image_url",
            "image_url": {"url": data_url},
        })

    def test_vision_adapter_rejects_digest_mismatch_before_network_call(self):
        image_bytes = b"\xff\xd8\xff" + b"wrong-digest"
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")
        with patch("prototype.m19_ai_review_executor.urllib.request.urlopen") as opener:
            provider = OpenAICompatibleChatProvider(
                api_key="vision-test-key", model="vision-model",
                base_url="https://api.example.test/v1",
            )
            with self.assertRaisesRegex(M19QueueError, "SHA-256"):
                provider.complete_json(
                    system_prompt="inspect",
                    user_payload={"m19_vision_images": [{
                        "witness_id": "p09", "sha256": "0" * 64,
                        "media_type": "image/jpeg", "data_url": data_url,
                    }]},
                )
        opener.assert_not_called()

    def test_vision_adapter_rejects_mime_magic_mismatch_before_network_call(self):
        image_bytes = b"\x89PNG\r\n\x1a\n" + b"not-a-jpeg"
        data_url = "data:image/jpeg;base64," + base64.b64encode(image_bytes).decode("ascii")
        with patch("prototype.m19_ai_review_executor.urllib.request.urlopen") as opener:
            provider = OpenAICompatibleChatProvider(
                api_key="vision-test-key", model="vision-model",
                base_url="https://api.example.test/v1",
            )
            with self.assertRaisesRegex(M19QueueError, "media type"):
                provider.complete_json(
                    system_prompt="inspect",
                    user_payload={"m19_vision_images": [{
                        "witness_id": "p09",
                        "sha256": hashlib.sha256(image_bytes).hexdigest(),
                        "media_type": "image/jpeg",
                        "data_url": data_url,
                    }]},
                )
        opener.assert_not_called()


    def test_abstain_may_leave_claim_and_text_layer_empty(self):
        class AbstainProvider(FakeProvider):
            def complete_json(self, *, system_prompt, user_payload):
                reply = super().complete_json(
                    system_prompt=system_prompt, user_payload=user_payload,
                )
                result = dict(reply.result)
                result.update({
                    "decision": "abstain",
                    "claim": "",
                    "text_layer": "",
                    "shared_basis": [],
                    "scope_conditions": [],
                    "causal_status": "unknown",
                    "rationale": "The mixed or uncertain passage does not support one defensible proposition.",
                })
                return ProviderReply(
                    provider=reply.provider, model_id=reply.model_id,
                    invocation_id=reply.invocation_id, created_at=reply.created_at,
                    result=result,
                )

        result = execute_m19_candidate_review(queue_row(), AbstainProvider())
        self.assertEqual(result["m19_packet"]["annotations"][0]["decision"], "abstain")
        self.assertEqual(result["m19_packet"]["annotations"][0]["claim"], "")
        self.assertEqual(result["m19_packet"]["adjudication"]["decision"], "abstain")
        self.assertEqual(result["m19_packet"]["adjudication"]["claim"], "")
        self.assertFalse(result["gold_admitted"])
        self.assertFalse(result["training_eligible"])

    def test_out_of_schema_causal_label_is_conservatively_normalized_and_audited(self):
        class DescriptiveAdjudicatorProvider(FakeProvider):
            def complete_json(self, *, system_prompt, user_payload):
                reply = super().complete_json(
                    system_prompt=system_prompt, user_payload=user_payload,
                )
                if "adjudicator" not in system_prompt.lower():
                    return reply
                result = dict(reply.result)
                result["causal_status"] = "descriptive"
                return ProviderReply(
                    provider=reply.provider, model_id=reply.model_id,
                    invocation_id=reply.invocation_id, created_at=reply.created_at,
                    result=result,
                )

        result = execute_m19_candidate_review(
            queue_row(), DescriptiveAdjudicatorProvider(),
        )
        self.assertEqual(
            result["m19_packet"]["adjudication"]["causal_status"], "unknown",
        )
        self.assertEqual(
            result["ai_review_execution"]["result_normalizations"],
            [{
                "role": "adjudicator",
                "field": "causal_status",
                "original_value": "descriptive",
                "normalized_value": "unknown",
                "reason": "value is outside the M19 causal-status enum; conservatively mapped to unknown",
            }],
        )

    def test_queue_tasks_execute_concurrently_with_append_only_journal(self):
        rows = []
        for index in (1, 2):
            row = queue_row()
            row["case_id"] = f"case-parallel-{index}"
            row["m19_packet"]["case_id"] = row["case_id"]
            row["m19_packet"]["independence_group"] = f"work:laozi:{index}"
            rows.append(row)

        state = ConcurrentState()
        reviewer_a = ConcurrentFakeProvider("test-model-a", state)
        reviewer_b = ConcurrentFakeProvider("test-model-b", state)
        adjudicator = ConcurrentFakeProvider("test-model-adjudicator", state)
        with tempfile.TemporaryDirectory() as directory:
            source, manifest = write_input_queue(directory, rows)
            output = Path(directory) / "reviewed.jsonl"
            summary = execute_jsonl_queue(
                input_path=source, output_path=output, manifest_path=manifest,
                provider=reviewer_a, reviewer_b_provider=reviewer_b,
                adjudicator_provider=adjudicator, limit=2, max_workers=2,
            )
            results = _read_test_jsonl(output)

        self.assertEqual(summary["completed_this_run"], 2)
        self.assertEqual(summary["invocation_checkpoints"], 6)
        self.assertEqual(summary["max_workers_used"], 2)
        self.assertGreaterEqual(state.max_active, 2)
        self.assertEqual(
            [row["case_id"] for row in results],
            ["case-parallel-1", "case-parallel-2"],
        )
        self.assertEqual([reviewer_a.calls, reviewer_b.calls, adjudicator.calls], [2, 2, 2])

    def test_http_adapter_retries_rate_limit_with_retry_after(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, tb):
                return False

            def read(self):
                return json.dumps({
                    "id": "chatcmpl-after-retry",
                    "model": "test-model",
                    "choices": [{
                        "message": {"content": json.dumps({"decision": "abstain"})},
                    }],
                }).encode("utf-8")

        rate_limit = urllib.error.HTTPError(
            "https://api.example.test/v1/chat/completions",
            429, "rate limited", {"Retry-After": "0"}, io.BytesIO(b""),
        )
        with patch(
            "prototype.m19_ai_review_executor.urllib.request.urlopen",
            side_effect=[rate_limit, FakeResponse()],
        ) as opener, patch("prototype.m19_ai_review_executor.time.sleep") as sleep:
            provider = OpenAICompatibleChatProvider(
                api_key="test-secret", model="test-model",
                base_url="https://api.example.test/v1",
            )
            reply = provider.complete_json(
                system_prompt="return JSON", user_payload={"case_id": "case-1"},
            )
        self.assertEqual(reply.invocation_id, "chatcmpl-after-retry")
        self.assertEqual(opener.call_count, 2)
        sleep.assert_called_once_with(0.0)

    def test_invalid_model_evidence_ids_force_audited_abstention(self):
        class InvalidEvidenceProvider(FakeProvider):
            def complete_json(self, *, system_prompt, user_payload):
                reply = super().complete_json(
                    system_prompt=system_prompt, user_payload=user_payload,
                )
                if len(self.calls) == 1:
                    result = dict(reply.result)
                    result["evidence_refs"] = ["m1:invented-reference"]
                    return ProviderReply(
                        provider=reply.provider, model_id=reply.model_id,
                        invocation_id=reply.invocation_id,
                        created_at=reply.created_at, result=result,
                    )
                return reply

        row = queue_row()
        result = execute_m19_candidate_review(row, InvalidEvidenceProvider())
        annotation = result["m19_packet"]["annotations"][0]
        expected_ref = _m1_reference_manifest(row)[0]["reference_id"]
        self.assertEqual(annotation["decision"], "abstain")
        self.assertEqual(annotation["claim"], "")
        self.assertEqual(annotation["evidence_refs"], [expected_ref])
        self.assertIn(
            "invalid M1 evidence references",
            annotation["rationale"],
        )
        fields = {
            item["field"]
            for item in result["ai_review_execution"]["result_normalizations"]
            if item["role"] == "reviewer_a"
        }
        self.assertIn("evidence_refs", fields)
        self.assertIn("decision", fields)

    def test_malformed_layer_and_missing_shared_basis_are_conservatively_normalized(self):
        class MalformedPrimaryProvider(FakeProvider):
            def complete_json(self, *, system_prompt, user_payload):
                reply = super().complete_json(
                    system_prompt=system_prompt, user_payload=user_payload,
                )
                if len(self.calls) == 1:
                    result = dict(reply.result)
                    result["text_layer"] = {
                        "base_text": "base text",
                        "commentary_or_paratext": "later annotation",
                    }
                    result["shared_basis"] = []
                    result["scope_conditions"] = []
                    return ProviderReply(
                        provider=reply.provider, model_id=reply.model_id,
                        invocation_id=reply.invocation_id,
                        created_at=reply.created_at, result=result,
                    )
                return reply

        result = execute_m19_candidate_review(
            queue_row(), MalformedPrimaryProvider(),
        )
        annotation = result["m19_packet"]["annotations"][0]
        self.assertEqual(annotation["decision"], "conditional")
        self.assertEqual(
            annotation["text_layer"],
            "mixed_text: base_text; commentary_or_paratext",
        )
        self.assertTrue(annotation["scope_conditions"])
        self.assertEqual(
            result["ai_review_execution"]["adjudication_input_sha256"],
            result["ai_review_execution"]["adjudicator"]["input_sha256"],
        )
        fields = {
            item["field"]
            for item in result["ai_review_execution"]["result_normalizations"]
            if item["role"] == "reviewer_a"
        }
        self.assertEqual(fields, {"text_layer", "decision", "scope_conditions"})
        self.assertFalse(result["gold_admitted"])

if __name__ == "__main__":
    unittest.main()
