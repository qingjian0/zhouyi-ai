from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prototype.classical_g1_claim_review import (
    GROUPS,
    G1_SYSTEM_PROMPT,
    _estimate_unit_cost,
    build_review_units,
    execute_g1_claim_reviews,
)
from prototype.m19_ai_review_executor import ProviderReply
from prototype.yixiang_annotation_adjudication import annotation_result_sha256


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def fixture_data():
    by_group = {}
    for group_id, ids in GROUPS:
        case_id = {
            "zhouyi-shuogua-guanbian": "classical16:zhouyi_shiyi:shuogua",
            "mozi-xiaoqu-tuilei": "classical16:mozi:KR3j0002_011",
            "mozi-xiaoqu-caution": "classical16:mozi:KR3j0002_011",
            "xunzi-zhengming-tonglei": "classical16:xunzi:KR3a0002_016",
            "lushi-chunqiu-yingtong": "classical16:lvshi_chunqiu:KR3j0009_013",
            "xunzi-zhengming-tuilei": "classical16:xunzi:KR3a0002_016",
            "xunzi-jiebi-multidifference": "classical16:xunzi:KR3a0002_015",
            "xunzi-jiebi-xuzhijing": "classical16:xunzi:KR3a0002_015",
            "zhouyi-shuogua-functional": "classical16:zhouyi_shiyi:shuogua",
            "guanzi-banfa": "classical16:guan_zi:KR3c0001_021",
            "zhuangzi-qiwulun": "classical16:zhuangzi:KR5c0126_002",
            "mojing-jingshuoshang-difference": "classical16:mozi:KR3j0002_010",
            "zhouyi-xici-lower": "classical16:zhouyi_shiyi:xici_lower",
        }[group_id]
        by_group[group_id] = case_id

    def quote_for(group_id, suggestion_id):
        if group_id == "xunzi-zhengming-tuilei":
            return "荀子共用证据句"
        if group_id == "lushi-chunqiu-yingtong":
            return (
                "類固相召氣同則合聲比則應"
                if suggestion_id.startswith("lushi-chunqiu-yingtong-001:")
                else "類固相召氣同則合聲比則應鼓宮而宮動"
            )
        return "证据-" + suggestion_id

    case_texts = {case_id: [] for case_id in set(by_group.values())}
    for group_id, ids in GROUPS:
        for suggestion_id in ids:
            case_texts[by_group[group_id]].append(quote_for(group_id, suggestion_id))
    source_texts = {
        case_id: "前文。" + "。".join(quotes) + "。后文。"
        for case_id, quotes in case_texts.items()
    }

    queue_rows = []
    source_identity = {}
    for case_id, text in source_texts.items():
        raw = text.encode("utf-8")
        document_id = "m1:" + case_id
        reference = {
            "document_id": document_id,
            "chunk_id": "chunk-" + sha(raw)[:12],
            "content_sha256": sha(raw),
            "byte_start": 0,
            "byte_end": len(raw),
            "source_version": "manifest-sha256:" + "a" * 64,
        }
        work_id = case_id.split(":")[1]
        work_title = work_id
        source_family = "ect_krp" if work_id != "zhouyi_shiyi" else "gujilab_ten_wings"
        row = {
            "case_id": case_id,
            "work_id": work_id,
            "work_title": work_title,
            "source_family": source_family,
            "license_id": "CC0-1.0" if source_family.startswith("gujilab") else "CC BY-SA 4.0",
            "upstream_url": "https://example.org/source",
            "upstream_commit": "b" * 40,
            "upstream_record_id": case_id.rsplit(":", 1)[-1],
            "textual_layer_candidate": "传文",
            "text": text,
            "text_sha256": sha(raw),
            "m1_record_span": {
                "document_id": document_id,
                "byte_start": 0,
                "byte_end": len(raw),
                "span_sha256": sha(raw),
            },
            "m1_evidence_refs": [reference],
            "m19_packet": {
                "claim_kind": "pending_claim_extraction",
                "source": {
                    "source_status": "unverified_transcription",
                    "work_id": work_id,
                    "edition_id": "pending-edition",
                    "witness_id": "candidate-only",
                    "locator": "fixture",
                    "transcription": text,
                    "verification_refs": [],
                    "verified_by": [],
                    "verification_note": "fixture",
                },
            },
        }
        queue_rows.append(row)
        source_identity[case_id] = (document_id, raw, reference, text)

    suggestions = []
    for group_id, ids in GROUPS:
        case_id = by_group[group_id]
        document_id, raw, reference, text = source_identity[case_id]
        for suggestion_id in ids:
            quote = quote_for(group_id, suggestion_id)
            start = raw.index(quote.encode("utf-8"))
            quote_raw = quote.encode("utf-8")
            end = start + len(quote_raw)
            quote_sha = sha(quote_raw)
            claim_id = suggestion_id.split(":")[-1]
            suggestion = {
                "schema_version": "classical-existing-claim-suggestion-v1",
                "suggestion_id": suggestion_id,
                "suggestion_status": "unreviewed_candidate_reuse",
                "review_task_case_id": case_id,
                "source_record_id": (
                    "record-" + case_id + "-overlap"
                    if group_id == "lushi-chunqiu-yingtong"
                    and suggestion_id.startswith("lushi-chunqiu-yingtong-physical-analogy")
                    else "record-" + case_id
                ),
                "work_id": case_id.split(":")[1],
                "work_title": case_id.split(":")[1],
                "license_id": "CC0-1.0" if case_id.split(":")[1] == "zhouyi_shiyi" else "CC BY-SA 4.0",
                "matched_m1_source_text": quote,
                "quote_sha256": quote_sha,
                "match_method": "exact",
                "gold_admitted": False,
                "training_eligible": False,
                "existing_claim": {
                    "claim_id": claim_id,
                    "subject": "原文对象",
                    "predicate": "原文关系",
                    "object": "谨慎解释",
                    "scope": "仅限原文语境",
                    "conditions": ["不外推"],
                    "counterevidence": [],
                    "interpretive_note": "",
                },
                "m1_quote_span": {
                    "document_id": document_id,
                    "byte_start": start,
                    "byte_end": end,
                    "span_sha256": quote_sha,
                    "m1_evidence_spans": [{
                        **reference,
                        "span_byte_start": start,
                        "span_byte_end": end,
                        "span_sha256": quote_sha,
                    }],
                },
            }
            suggestions.append(suggestion)
    return suggestions, queue_rows


class FakeProvider:
    provider = "deepseek"
    model = "deepseek-flash"
    base_url = "https://api.deepseek.com/v1"
    max_output_tokens = 256
    thinking_mode = "disabled"

    def __init__(self):
        self.calls = 0

    def complete_json(self, *, system_prompt, user_payload):
        self.calls += 1
        return ProviderReply(
            provider=self.provider,
            model_id=self.model,
            invocation_id=f"fake-invocation-{self.calls}",
            created_at=datetime.now(timezone.utc).isoformat(),
            result={
                "decision": "accept",
                "claim": user_payload["candidate_claims"][0]["object"],
                "text_layer": user_payload["textual_layer_candidate"] or "传文",
                "shared_basis": ["由所引文字直接支持"],
                "non_shared_basis": [],
                "scope_conditions": [],
                "required_invariants": ["不超出原文语境"],
                "known_counterexamples": [],
                "causal_status": "symbolic",
                "evidence_refs": [user_payload["m1_evidence_reference_ids"][0]],
                "rationale": "该解释与明确引文相符，暂不据此推论历史因果。",
            },
        )


class ClassicalG1ClaimReviewTests(unittest.TestCase):
    def test_prompt_meets_provider_json_mode_requirements(self):
        self.assertIn("json", G1_SYSTEM_PROMPT)
        self.assertIn('"decision":"conditional"', G1_SYSTEM_PROMPT)
        self.assertIn('"evidence_refs"', G1_SYSTEM_PROMPT)
        self.assertIn('"rationale"', G1_SYSTEM_PROMPT)

    def test_deduplicates_16_suggestions_into_13_source_evidence_groups(self):
        suggestions, queue = fixture_data()
        units = build_review_units(suggestions=suggestions, queue_rows=queue)
        self.assertEqual(len(suggestions), 16)
        self.assertEqual(len(units), 13)
        xunzi = next(x for x in units if x["group_id"] == "xunzi-zhengming-tuilei")
        self.assertEqual(len(xunzi["candidate_suggestion_ids"]), 3)
        self.assertEqual(len(xunzi["quote_spans"]), 1)
        lushi = next(x for x in units if x["group_id"] == "lushi-chunqiu-yingtong")
        self.assertEqual(len(lushi["candidate_suggestion_ids"]), 2)
        self.assertEqual(len(lushi["candidate_source_record_ids"]), 2)
        self.assertEqual(lushi["source_record_id"], lushi["upstream_record_id"])
        self.assertEqual(len(lushi["quote_spans"]), 2)
        self.assertTrue(all(not x["gold_admitted"] and not x["training_eligible"] for x in units))

    def test_rejects_tampered_candidate_quote_digest(self):
        suggestions, queue = fixture_data()
        suggestions[0]["m1_quote_span"]["span_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "quote SHA-256 mismatch"):
            build_review_units(suggestions=suggestions, queue_rows=queue)

    def test_rejects_quote_offsets_that_do_not_select_the_same_m1_bytes(self):
        suggestions, queue = fixture_data()
        suggestions[0]["m1_quote_span"]["byte_start"] += 1
        suggestions[0]["m1_quote_span"]["byte_end"] += 1
        for ref in suggestions[0]["m1_quote_span"]["m1_evidence_spans"]:
            ref["span_byte_start"] += 1
            ref["span_byte_end"] += 1
        with self.assertRaisesRegex(ValueError, "absolute byte offsets"):
            build_review_units(suggestions=suggestions, queue_rows=queue)

    def test_one_reviewer_per_group_produces_v5_g1_attestations_and_resumes_without_calls(self):
        suggestions, queue = fixture_data()
        units = build_review_units(suggestions=suggestions, queue_rows=queue)
        provider = FakeProvider()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "reviewed.jsonl"
            journal = root / "invocations.jsonl"
            probe = execute_g1_claim_reviews(
                units=units,
                output_path=output,
                journal_path=journal,
                queue_manifest_sha256="c" * 64,
                provider=provider,
                budget_cny=5.0,
                max_output_tokens=256,
                unit_limit=1,
            )
            probe_rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(provider.calls, 1)
            self.assertEqual(probe["completed_g1_reviews"], 1)
            self.assertEqual(probe["review_units_with_results"], 1)
            self.assertEqual(probe["total_review_units"], 13)
            self.assertEqual(probe["invocation_checkpoints"], 1)
            self.assertEqual(probe["thinking_mode"], "disabled")
            self.assertEqual(probe["provider"], "deepseek")

            resumed = execute_g1_claim_reviews(
                units=units,
                output_path=output,
                journal_path=journal,
                queue_manifest_sha256="c" * 64,
                provider=provider,
                budget_cny=5.0,
                max_output_tokens=256,
                unit_limit=13,
                resume=True,
            )
            rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(provider.calls, 13)
            self.assertEqual(resumed["completed_g1_reviews"], 13)
            self.assertEqual(resumed["review_units_with_results"], 13)
            self.assertEqual(resumed["invocation_checkpoints"], 13)
            self.assertEqual(resumed["gold_admitted"], 0)
            self.assertEqual(resumed["training_eligible"], 0)
            for row in rows:
                self.assertEqual(row["admission_tier"], "G1")
                self.assertEqual(len(row["ai_review_attestations"]), 1)
                self.assertEqual(row["ai_review_attestations"][0]["role"], "independent_reviewer")
                self.assertFalse(row["ai_review_attestations"][0]["prior_reviews_visible"])
                self.assertEqual(row["ai_review_attestations"][0]["output_sha256"], annotation_result_sha256(row["ai_review_attestations"][0]["result"]))

    def test_cost_estimate_stays_under_five_yuan_for_the_bounded_batch(self):
        suggestions, queue = fixture_data()
        units = build_review_units(suggestions=suggestions, queue_rows=queue)
        upper = sum(_estimate_unit_cost(unit, 512)[2] for unit in units)
        self.assertLess(upper, 5.0)


if __name__ == "__main__":
    unittest.main()
