import unittest
from copy import deepcopy
from dataclasses import replace

from prototype.yixiang_annotation_adjudication import *


def source(status="critical_edition"):
    return SourceVerification(
        status, "mozi-xiaoqu", "critical-edition-1", "witness-a",
        "卷十一/小取/段3", "白马，马也。", ("scan:page-11",),
        ("collator-1",), "影印页与转录逐字核对",
    )


def annotation(reviewer="reviewer-a", decision="accept", **changes):
    values = dict(
        reviewer_id=reviewer, decision=decision, claim="白马属于马类。",
        text_layer="main_text",
        shared_basis=("category-membership",) if decision == "accept" else (),
        non_shared_basis=(), scope_conditions=(),
        required_invariants=("predicate-preservation",),
        known_counterexamples=(), causal_status="unknown",
        evidence_refs=("passage:3",),
        rationale="依据所引文本与上下文作出标注。",
        reviewer_type="ai_system", model_provider="openai",
        model_id="gpt-6", model_version="2026-12-01",
        invocation_id=f"invocation-{reviewer}",
        prompt_sha256="a" * 64, input_sha256="b" * 64,
        output_sha256="0" * 64,
        reviewed_at="2026-12-01T06:00:00Z",
        prior_reviews_visible=False,
    )
    values.update(changes)
    values["output_sha256"] = annotation_result_sha256(values)
    return IndependentAnnotation(**values)


def adjudication(decision="accept", adjudicator="adjudicator-c", **changes):
    values = dict(
        decision=decision, adjudicator_id=adjudicator,
        rationale="经复核原文、异文与两份独立 AI 标注，形成最终裁决。",
        evidence_refs=("adjudication:record-1",),
        claim="白马属于马类。", text_layer="main_text",
        relation_families=("structural",),
        shared_basis=("category-membership",) if decision == "accept" else (),
        non_shared_basis=(),
        scope_conditions=("同一谓词适用范围",) if decision == "conditional" else (),
        required_invariants=("predicate-preservation",),
        known_counterexamples=(), causal_status="unknown",
        adjudicator_type="ai_system", model_provider="openai",
        model_id="gpt-6", model_version="2026-12-01",
        invocation_id=f"adjudication-{adjudicator}",
        prompt_sha256="c" * 64, input_sha256="d" * 64,
        output_sha256="0" * 64,
        reviewed_at="2026-12-01T06:05:00Z",
        prior_reviews_visible=True,
        ordered_relation_ids=(), order_evidence_refs=(),
        annotation_schema_version=1,
    )
    values.update(changes)
    values["output_sha256"] = adjudication_result_sha256(values)
    return FinalAdjudication(**values)


def packet(**changes):
    values = dict(
        case_id="case-1", claim_kind="taxonomic_similarity",
        independence_group="work:mozi-xiaoqu", source=source(),
        annotations=(annotation(), annotation("reviewer-b")),
        adjudication=None,
    )
    values.update(changes)
    result = ReviewPacket(**values)
    input_digest = m19_review_input_sha256(result)
    result = replace(
        result,
        annotations=tuple(
            replace(item, input_sha256=input_digest)
            for item in result.annotations
        ),
    )
    if result.adjudication is not None:
        result = replace(
            result,
            adjudication=replace(
                result.adjudication,
                input_sha256=m19_adjudication_input_sha256(result),
            ),
        )
    return result


class M19Tests(unittest.TestCase):
    def test_two_agreeing_ai_reviews_need_explicit_adjudication(self):
        self.assertEqual(assess_review_packet(packet()).status, ReviewStatus.READY_FOR_ADJUDICATION)

    def test_disagreement_is_preserved(self):
        p = packet(annotations=(annotation(), annotation("reviewer-b", decision="reject", shared_basis=())))
        result = assess_review_packet(p)
        self.assertEqual(result.status, ReviewStatus.REVIEWER_CONFLICT)
        self.assertIn("decision", result.disagreement_fields)

    def test_source_unverified_blocks_gold(self):
        result = assess_review_packet(packet(
            source=source("unverified_transcription"), adjudication=adjudication(),
        ))
        self.assertEqual(result.status, ReviewStatus.SOURCE_UNVERIFIED)
        self.assertFalse(result.gold_eligible)

    def test_two_ai_reviewers_and_final_ai_adjudicator_enable_export(self):
        case = to_benchmark_case(packet(adjudication=adjudication()), split_group="test")
        self.assertEqual(case["label_status"], "adjudicated")
        self.assertEqual(len(case["reviewers"]), 2)
        self.assertEqual(case["gold_decision"], "accept")

    def test_export_rejects_missing_adjudication(self):
        with self.assertRaises(ValueError):
            to_benchmark_case(packet(), split_group="test")

    def test_export_rejects_exploratory_split(self):
        with self.assertRaises(ValueError):
            to_benchmark_case(packet(adjudication=adjudication()), split_group="exploratory")

    def test_adjudicator_must_be_distinct(self):
        p = packet(adjudication=adjudication(adjudicator="reviewer-a"))
        with self.assertRaisesRegex(ValueError, "distinct"):
            assess_review_packet(p)

    def test_duplicate_ai_reviewer_ids_rejected(self):
        with self.assertRaises(ValueError):
            assess_review_packet(packet(annotations=(annotation(), annotation("reviewer-a"))))

    def test_fewer_than_two_ai_reviews_is_insufficient(self):
        result = assess_review_packet(packet(annotations=(annotation(),)))
        self.assertEqual(result.status, ReviewStatus.INSUFFICIENT_REVIEWS)
        self.assertIn("fewer_than_two_independent_ai_reviewers", result.blockers)

    def test_verified_source_requires_verification_evidence(self):
        s = source()
        bad = SourceVerification(
            s.source_status, s.work_id, s.edition_id, s.witness_id, s.locator,
            s.transcription, (), s.verified_by, s.verification_note,
        )
        with self.assertRaises(ValueError):
            assess_review_packet(packet(source=bad))

    def test_source_verifier_cannot_be_an_ai_reviewer(self):
        s = source()
        bad = SourceVerification(
            s.source_status, s.work_id, s.edition_id, s.witness_id, s.locator,
            s.transcription, s.verification_refs, ("reviewer-a",), s.verification_note,
        )
        result = assess_review_packet(packet(source=bad))
        self.assertIn("source_verifier_overlaps_ai_reviewer", result.blockers)

    def test_accept_requires_shared_basis(self):
        with self.assertRaises(ValueError):
            assess_review_packet(packet(annotations=(
                annotation(shared_basis=()), annotation("reviewer-b"),
            )))

    def test_conditional_requires_scope(self):
        with self.assertRaises(ValueError):
            assess_review_packet(packet(annotations=(
                annotation(decision="conditional", scope_conditions=()),
                annotation("reviewer-b"),
            )))

    def test_final_abstain_is_adjudicated_but_not_gold_eligible(self):
        reviewed = packet(adjudication=adjudication(decision="abstain"))
        assessment = assess_review_packet(reviewed)
        self.assertEqual(assessment.status, ReviewStatus.ADJUDICATED)
        self.assertFalse(assessment.gold_eligible)
        self.assertIn("ai_content_decisions_not_all_accept", assessment.blockers)
        with self.assertRaisesRegex(ValueError, "not gold eligible"):
            to_benchmark_case(reviewed, split_group="holdout")

    def test_gold_requires_unconditional_accept_from_both_reviewers_and_adjudicator(self):
        reviewed = packet(
            annotations=(
                annotation(decision="conditional", scope_conditions=("bounded scope",)),
                annotation("reviewer-b"),
            ),
            adjudication=adjudication(decision="accept"),
        )
        assessment = assess_review_packet(reviewed)
        self.assertEqual(assessment.status, ReviewStatus.ADJUDICATED)
        self.assertFalse(assessment.gold_eligible)
        self.assertIn("ai_content_decisions_not_all_accept", assessment.blockers)

    def test_ai_reviewer_disagreement_can_be_resolved_by_separate_ai_adjudicator(self):
        p = packet(
            annotations=(annotation(), annotation("reviewer-b", decision="reject", shared_basis=())),
            adjudication=adjudication(decision="conditional"),
        )
        self.assertTrue(assess_review_packet(p).gold_eligible)

    def test_no_auto_gold_from_unanimity(self):
        self.assertFalse(assess_review_packet(packet()).gold_eligible)

    def test_evidence_references_are_combined_in_export(self):
        case = to_benchmark_case(packet(adjudication=adjudication()), split_group="dev")
        self.assertIn("scan:page-11", case["evidence_refs"])
        self.assertIn("adjudication:record-1", case["evidence_refs"])
        self.assertEqual(case["target_claim"], "白马属于马类。")
        self.assertEqual(case["relation_families"], ["structural"])

    def test_missing_source_locator_rejected(self):
        s = source()
        bad = SourceVerification(
            s.source_status, s.work_id, s.edition_id, s.witness_id, "",
            s.transcription, s.verification_refs, s.verified_by, s.verification_note,
        )
        with self.assertRaises(ValueError):
            assess_review_packet(packet(source=bad))

    def test_duplicate_evidence_refs_rejected(self):
        a = annotation(evidence_refs=("same", "same"))
        with self.assertRaises(ValueError):
            assess_review_packet(packet(annotations=(a, annotation("reviewer-b"))))

    def test_disagreement_export_uses_final_ai_adjudicator_content(self):
        p = packet(
            annotations=(annotation(), annotation("reviewer-b", decision="reject", shared_basis=())),
            adjudication=adjudication(
                decision="conditional", shared_basis=(),
                scope_conditions=("仅在类别谓词保持时",),
                claim="仅在限定条件下可作类推。",
                relation_families=("structural", "functional"),
            ),
        )
        case = to_benchmark_case(p, split_group="test")
        self.assertEqual(case["target_claim"], "仅在限定条件下可作类推。")
        self.assertEqual(case["gold_decision"], "conditional")
        self.assertEqual(case["scope_conditions"], ["仅在类别谓词保持时"])
        self.assertEqual(case["relation_families"], ["structural", "functional"])

    def test_export_runs_m8_validation_and_preserves_ai_provenance(self):
        case = to_benchmark_case(packet(adjudication=adjudication()), split_group="test")
        self.assertEqual(case["source_status"], "critical_edition")
        provenance = case["ai_review_provenance"]
        self.assertEqual(provenance["schema_version"], 1)
        self.assertEqual(len(provenance["reviewers"]), 2)
        self.assertTrue(provenance["adjudicator"]["prior_reviews_visible"])
        self.assertFalse(provenance["reviewers"][0]["prior_reviews_visible"])
        bad_provenance = deepcopy(case)
        bad_provenance["ai_review_provenance"]["adjudicator"]["output_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "output_sha256 does not match"):
            validate_case(bad_provenance)
        bad = packet(claim_kind="not-an-m8-claim-kind", adjudication=adjudication())
        with self.assertRaises(ValueError):
            to_benchmark_case(bad, split_group="test")

    def test_versioned_composition_order_requires_order_evidence(self):
        ordered = adjudication(
            ordered_relation_ids=("relation-a", "relation-b"),
            order_evidence_refs=("adjudication:record-1",),
            annotation_schema_version=2,
        )
        self.assertTrue(assess_review_packet(packet(adjudication=ordered)).gold_eligible)
        missing = adjudication(
            ordered_relation_ids=("relation-a", "relation-b"),
            order_evidence_refs=(), annotation_schema_version=2,
        )
        with self.assertRaisesRegex(ValueError, "requires at least two relation IDs"):
            assess_review_packet(packet(adjudication=missing))
        legacy = adjudication(
            ordered_relation_ids=("relation-a", "relation-b"),
            order_evidence_refs=("adjudication:record-1",),
        )
        with self.assertRaisesRegex(ValueError, "schema-v1"):
            assess_review_packet(packet(adjudication=legacy))

    def test_ai_reviewer_cannot_claim_human_identity(self):
        bad = annotation(reviewer_type="human_reviewer")
        with self.assertRaisesRegex(ValueError, "AI system"):
            assess_review_packet(packet(annotations=(bad, annotation("reviewer-b"))))

    def test_primary_ai_reviews_must_be_blind_to_other_review_output(self):
        bad = annotation(prior_reviews_visible=True)
        with self.assertRaisesRegex(ValueError, "review-visibility"):
            assess_review_packet(packet(annotations=(bad, annotation("reviewer-b"))))

    def test_ai_reviewer_output_digest_must_match_structured_result(self):
        bad = replace(annotation(), output_sha256="f" * 64)
        with self.assertRaisesRegex(ValueError, "does not match"):
            assess_review_packet(packet(annotations=(bad, annotation("reviewer-b"))))

    def test_ai_reviewer_input_digest_must_bind_exact_source_packet(self):
        p = packet()
        bad = replace(p.annotations[0], input_sha256="e" * 64)
        p = replace(p, annotations=(bad, p.annotations[1]))
        with self.assertRaisesRegex(ValueError, "input digest does not bind"):
            assess_review_packet(p)

    def test_ai_adjudicator_input_digest_must_bind_both_primary_outputs(self):
        p = packet(adjudication=adjudication())
        bad = replace(p.adjudication, input_sha256="e" * 64)
        p = replace(p, adjudication=bad)
        with self.assertRaisesRegex(ValueError, "adjudicator input digest"):
            assess_review_packet(p)

    def test_independent_ai_reviewers_need_distinct_invocations(self):
        second = annotation("reviewer-b", invocation_id="invocation-reviewer-a")
        with self.assertRaisesRegex(ValueError, "distinct invocations"):
            assess_review_packet(packet(annotations=(annotation(), second)))

    def test_ai_adjudicator_must_use_a_separate_invocation(self):
        bad = adjudication(invocation_id="invocation-reviewer-a")
        with self.assertRaisesRegex(ValueError, "separate invocation"):
            assess_review_packet(packet(adjudication=bad))

    def test_malformed_enum_values_raise_value_error(self):
        with self.assertRaises(ValueError):
            assess_review_packet(packet(source=SourceVerification(
                [], "w", "e", "v", "loc", "text", (), (), "note",
            )))
        with self.assertRaises(ValueError):
            assess_review_packet(packet(annotations=(
                annotation(decision=[]), annotation("reviewer-b"),
            )))
        with self.assertRaises(ValueError):
            assess_review_packet(packet(adjudication=adjudication(decision=[])))
        with self.assertRaises(ValueError):
            to_benchmark_case(packet(adjudication=adjudication()), split_group=[])


    def test_abstain_allows_empty_claim_and_text_layer(self):
        annotations = (
            annotation(
                decision="abstain", claim="", text_layer="",
                rationale="The mixed passage does not support a defensible proposition.",
            ),
            annotation(
                "reviewer-b", decision="abstain", claim="", text_layer="",
                rationale="The mixed passage does not support a defensible proposition.",
            ),
        )
        final = adjudication(
            decision="abstain", claim="", text_layer="",
            rationale="The primary reviewers agree that the mixed passage cannot support one bounded proposition.",
        )
        result = assess_review_packet(packet(
            annotations=annotations, adjudication=final,
        ))
        self.assertEqual(result.status, ReviewStatus.ADJUDICATED)
        self.assertFalse(result.gold_eligible)
        self.assertIn("ai_content_decisions_not_all_accept", result.blockers)

if __name__ == "__main__":
    unittest.main()
