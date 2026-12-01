import unittest

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_context import context_revision_context
from prototype.classiang_native_intervention_eval import (
    ContextInterventionPair,
    evaluate_context_interventions,
    evaluate_context_intervention_baselines,
)
from prototype.classiang_native_learning import CompositionLabel
from prototype.classiang_native_admission import NativeGoldAdmissionReceipt
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample, NativeRelationalCompositionModel, OrderAdjudication,
)
from prototype.classiang_native_parallel import ParallelSparseHyperedgeModel
from prototype.yixiang_context_revision_m22 import ContextRevision, ContextSnapshot, RevisionKind


def graph_fixture():
    evidence = (
        EvidenceRef("e1", "src", "family", "p.1", "CC-BY-4.0", True),
        EvidenceRef("e2", "src", "family", "p.2", "CC-BY-4.0", True),
    )
    symbols = (
        Symbol("a", "classical", "agent", (("kind", "active"),), ("e1",)),
        Symbol("b", "classical", "object", (("kind", "passive"),), ("e2",)),
    )
    relations = (
        Relation("r1", "initiates", (("agent", "a"), ("patient", "b")), ("e1",)),
        Relation("r2", "constrains", (("source", "b"), ("target", "a")), ("e2",)),
    )
    return SymbolGraph(evidence, symbols, relations)


def admitted_example(graph, example_id, context, split="ood_test"):
    label = CompositionLabel(
        example_id=example_id, group_id="case", source_family="family",
        relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
        label=1, reviewed=True, label_basis="ai_reviewed_pair",
        reviewer_id="reviewer-a", adjudication_id="adjudicator-c",
        reviewer_ids=("reviewer-a", "reviewer-b"),
        ai_review_provenance_sha256="c" * 64,
        scope="explicit-mechanism-order",
        conditions=("unconditional",), annotation_schema_version=2,
        composition_order=("r1", "r2"),
        composition_order_evidence_ids=("e1", "e2"),
    )
    receipt = NativeGoldAdmissionReceipt(
        example_id=example_id, case_id="case", split=split,
        source_lineage=("work", "edition", "witness"),
        native_evidence_ids=("e1", "e2"), m1_reference_count=2,
        verified_span_count=2, m2_record_sha256="a" * 64,
        m2_verification_sha256="b" * 64,
        ai_review_provenance_sha256="c" * 64,
    )
    order = OrderAdjudication(
        relation_ids=("r1", "r2"), evidence_ids=("e1", "e2"),
        reviewer_id="reviewer-a", adjudicator_id="adjudicator-c",
        scope="explicit-mechanism-order",
    )
    return AdmittedCompositionExample(label, receipt, order, context)


def revision(**overrides):
    before = ContextSnapshot(
        "ctx", 1, "ecology", "identify", ("shape",), (), ("same_scale",),
    )
    after = ContextSnapshot(
        "ctx", 2, "ecology", "predict", ("shape", "function"), (),
        ("same_scale", "same_actor"),
    )
    values = dict(
        revision_id="rev-1", before=before, after=after,
        kind=RevisionKind.REVISE, trigger_evidence_refs=("e1",),
        rationale="Task changed from identification to prediction.",
        affected_claim_ids=("claim-1",), revalidated_claim_ids=(),
        added_dimensions=("function",), retired_dimensions=(),
        added_excluded_dimensions=(), retired_excluded_dimensions=(),
        added_assumptions=("same_actor",), retired_assumptions=(),
        changed_axes=("goal",), reviewed=True,
    )
    values.update(overrides)
    return ContextRevision(**values)


class NativeContextInterventionTests(unittest.TestCase):
    def test_held_out_pair_is_bound_to_m22_revision_and_receipt_evidence(self):
        graph = graph_fixture()
        change = revision()
        revision_tokens = context_revision_context(change, claim_id="claim-1")
        base_context = ("task:identify", "season:spring")
        intervened_context = tuple(sorted(set(base_context) | set(revision_tokens)))
        base = admitted_example(graph, "base", base_context)
        intervened = admitted_example(graph, "intervened", intervened_context)
        changed = tuple(sorted(set(base_context).symmetric_difference(intervened_context)))
        pair = ContextInterventionPair(
            "pair-1", base, intervened, "explicit M22 goal and dimension revision",
            changed, change, "claim-1",
        )
        pair.validate(graph)
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=2, seed=7,
            context_values=tuple(sorted(set(base_context) | set(intervened_context))),
        )
        result = evaluate_context_interventions(model, graph, (pair,))
        self.assertEqual(result["pair_count"], 1)
        self.assertFalse(result["causal_identification_claim"])
        self.assertFalse(result["gold_generation"])
        row = result["results"][0]
        self.assertEqual(row["context_revision_id"], "rev-1")
        self.assertEqual(row["context_revision_status"], "stale_claims")
        self.assertFalse(row["claim_id_in_model_tokens"])


    def test_comparison_reports_recursive_predictor_and_m58_context_agnostic_control(self):
        graph = graph_fixture()
        change = revision()
        revision_tokens = context_revision_context(change, claim_id="claim-1")
        base_context = ("task:identify", "season:spring")
        intervened_context = tuple(sorted(set(base_context) | set(revision_tokens)))
        pair = ContextInterventionPair(
            "pair-1",
            admitted_example(graph, "base", base_context),
            admitted_example(graph, "intervened", intervened_context),
            "explicit M22 revision",
            tuple(sorted(set(base_context).symmetric_difference(intervened_context))),
            change,
            "claim-1",
        )
        context_values = tuple(sorted(set(base_context) | set(intervened_context)))
        parallel = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=8, max_order=2, seed=5,
            context_values=context_values,
        )
        recursive = NativeRelationalCompositionModel.initialize(
            graph, dimension=8, seed=5, context_values=context_values,
        )
        result = evaluate_context_intervention_baselines(
            parallel, recursive, graph, (pair,),
        )
        self.assertEqual(result["recursive_relational_composition"]["pair_count"], 1)
        self.assertEqual(result["m58_structural_control"]["pair_count"], 1)
        self.assertFalse(result["m58_structural_control"]["context_input_supported"])
        self.assertEqual(
            result["m58_structural_control"]["mapping_output_unchanged_rate"], 1.0,
        )
        self.assertFalse(result["causal_identification_claim"])
        self.assertFalse(result["gold_generation"])

    def test_pair_rejects_m22_trigger_evidence_outside_admission_receipts(self):
        graph = graph_fixture()
        change = revision(trigger_evidence_refs=("not-admitted",))
        revision_tokens = context_revision_context(change, claim_id="claim-1")
        base_context = ("task:identify",)
        intervened_context = tuple(sorted(set(base_context) | set(revision_tokens)))
        pair = ContextInterventionPair(
            "pair-1",
            admitted_example(graph, "base", base_context),
            admitted_example(graph, "intervened", intervened_context),
            "unadmitted trigger evidence",
            tuple(sorted(set(base_context).symmetric_difference(intervened_context))),
            change,
            "claim-1",
        )
        with self.assertRaisesRegex(ValueError, "covered by the paired M1/M2"):
            pair.validate(graph)

    def test_pair_rejects_revision_tokens_missing_from_intervened_context(self):
        graph = graph_fixture()
        change = revision()
        base_context = ("task:identify",)
        intervened_context = ("task:predict",)
        pair = ContextInterventionPair(
            "pair-1",
            admitted_example(graph, "base", base_context),
            admitted_example(graph, "intervened", intervened_context),
            "missing revision record",
            ("task:identify", "task:predict"),
            change,
            "claim-1",
        )
        with self.assertRaisesRegex(ValueError, "must include every M22 revision token"):
            pair.validate(graph)


if __name__ == "__main__":
    unittest.main()
