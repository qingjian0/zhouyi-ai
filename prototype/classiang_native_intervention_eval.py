"""Held-out, evidence-admitted context-intervention evaluation.

This reuses the native Gold DTOs and model inference API. It measures paired
prediction sensitivity to explicitly changed context tokens while holding the
adjudicated relation order and source lineage fixed. It is not causal
identification and does not manufacture counterfactual Gold labels.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Sequence

from prototype.classiang_native import SymbolGraph
from prototype.classiang_native_context import validate_context_revision_pair_context
from prototype.yixiang_context_revision_m22 import ContextRevision, assess_context_revision
from prototype.classiang_native_operator_model import (
    AdmittedCompositionExample,
    NativeCompositionQuery,
)
from prototype.classiang_native_parallel import ParallelSparseHyperedgeModel


@dataclass(frozen=True)
class ContextInterventionPair:
    pair_id: str
    base: AdmittedCompositionExample
    intervened: AdmittedCompositionExample
    intervention_description: str
    changed_context_tokens: tuple[str, ...]
    context_revision: ContextRevision | None = None
    claim_id: str | None = None

    def validate(self, graph: SymbolGraph) -> None:
        if not isinstance(self.pair_id, str) or not self.pair_id.strip():
            raise ValueError("pair_id must be non-empty text")
        if not isinstance(self.intervention_description, str) or not self.intervention_description.strip():
            raise ValueError("intervention_description must be non-empty text")
        if not isinstance(self.base, AdmittedCompositionExample) or not isinstance(
            self.intervened, AdmittedCompositionExample
        ):
            raise ValueError("both pair members must be admitted native examples")
        self.base.validate(graph)
        self.intervened.validate(graph)
        if self.base.receipt.split not in ("test", "ood_test") or (
            self.intervened.receipt.split != self.base.receipt.split
        ):
            raise ValueError("context interventions are evaluated only on one held-out split")
        if self.base.label.example_id == self.intervened.label.example_id:
            raise ValueError("paired examples must have distinct example IDs")
        if self.base.label.group_id != self.intervened.label.group_id:
            raise ValueError("paired examples must share one adjudicated group ID")
        if self.base.receipt.source_lineage != self.intervened.receipt.source_lineage:
            raise ValueError("paired examples must share exact source lineage")
        if self.base.order.relation_ids != self.intervened.order.relation_ids:
            raise ValueError("intervention must hold the adjudicated relation order fixed")
        if self.base.order.evidence_ids != self.intervened.order.evidence_ids:
            raise ValueError("paired examples must hold composition-order evidence fixed")
        # Check the pair-level human-review identity before the narrower
        # order-adjudication identity. Each member has already been validated
        # against its own M19 receipt above, so this reports the actual paired
        # review mismatch rather than masking it as an order-only mismatch.
        if (
            self.base.label.reviewer_id != self.intervened.label.reviewer_id
            or self.base.label.adjudication_id != self.intervened.label.adjudication_id
            or self.base.label.scope != self.intervened.label.scope
            or self.base.label.source_family != self.intervened.label.source_family
        ):
            raise ValueError("paired examples must share the same independent review, adjudication, scope, and source family")
        if (
            self.base.order.reviewer_id != self.intervened.order.reviewer_id
            or self.base.order.adjudicator_id != self.intervened.order.adjudicator_id
            or self.base.order.scope != self.intervened.order.scope
        ):
            raise ValueError("paired examples must share the same order adjudication and scope")
        if (
            not isinstance(self.base.context, tuple)
            or not isinstance(self.intervened.context, tuple)
            or len(set(self.base.context)) != len(self.base.context)
            or len(set(self.intervened.context)) != len(self.intervened.context)
        ):
            raise ValueError("paired contexts must be tuples of unique tokens")
        if not self.base.context or not self.intervened.context or self.base.context == self.intervened.context:
            raise ValueError("intervention must change a non-empty context")
        if not isinstance(self.changed_context_tokens, tuple) or not self.changed_context_tokens:
            raise ValueError("changed_context_tokens must be a non-empty tuple")
        if any(not isinstance(x, str) or not x.strip() for x in self.changed_context_tokens):
            raise ValueError("changed context tokens must be non-empty strings")
        if len(set(self.changed_context_tokens)) != len(self.changed_context_tokens):
            raise ValueError("changed context tokens must be unique")
        if self.context_revision is None:
            if self.claim_id is not None:
                raise ValueError("claim_id requires an explicit M22 context_revision")
        else:
            if self.claim_id is None:
                raise ValueError("M22 context_revision requires a claim_id for claim-specific staleness")
            validate_context_revision_pair_context(
                self.base.context,
                self.intervened.context,
                self.context_revision,
                claim_id=self.claim_id,
            )
            admitted_evidence = (
                set(self.base.receipt.native_evidence_ids)
                | set(self.intervened.receipt.native_evidence_ids)
            )
            if not set(self.context_revision.trigger_evidence_refs) <= admitted_evidence:
                raise ValueError("M22 trigger evidence must be covered by the paired M1/M2 admission receipts")
        actual_delta = set(self.base.context).symmetric_difference(self.intervened.context)
        if actual_delta != set(self.changed_context_tokens):
            raise ValueError("declared changed tokens must equal the exact context symmetric difference")


def evaluate_context_interventions(
    model: ParallelSparseHyperedgeModel,
    graph: SymbolGraph,
    pairs: Sequence[ContextInterventionPair],
    *,
    backend: str = "python",
) -> dict:
    """Evaluate paired, held-out context interventions without causal claims."""
    if not isinstance(model, ParallelSparseHyperedgeModel):
        raise TypeError("model must be ParallelSparseHyperedgeModel")
    if not isinstance(graph, SymbolGraph):
        raise TypeError("graph must be SymbolGraph")
    if not isinstance(pairs, (tuple, list)) or not pairs:
        raise ValueError("at least one context intervention pair is required")
    if backend not in ("python", "numpy"):
        raise ValueError("backend must be python or numpy")

    seen: set[str] = set()
    rows = []
    for pair in pairs:
        if not isinstance(pair, ContextInterventionPair):
            raise TypeError("pairs must contain ContextInterventionPair values")
        pair.validate(graph)
        if pair.pair_id in seen:
            raise ValueError("pair IDs must be unique")
        seen.add(pair.pair_id)
        order = pair.base.order.relation_ids
        base = model.predict_query(
            graph, NativeCompositionQuery(order, pair.base.context), backend=backend,
        )
        intervened = model.predict_query(
            graph, NativeCompositionQuery(order, pair.intervened.context), backend=backend,
        )
        base_label = pair.base.label.label
        intervened_label = pair.intervened.label.label
        base_prob = base["probabilities"]
        intervened_prob = intervened["probabilities"]
        l1 = sum(abs(float(base_prob[str(label)]) - float(intervened_prob[str(label)]))
                 for label in (0, 1, 2))
        rows.append({
            "pair_id": pair.pair_id,
            "split": pair.base.receipt.split,
            "intervention_description": pair.intervention_description,
            "changed_context_tokens": list(pair.changed_context_tokens),
            "context_revision_id": pair.context_revision.revision_id if pair.context_revision else None,
            "context_revision_status": assess_context_revision(pair.context_revision).status.value if pair.context_revision else None,
            "claim_id_in_model_tokens": False,
            "base_gold": base_label,
            "gold_label_changed": base_label != intervened_label,
            "reviewer_id": pair.base.label.reviewer_id,
            "adjudication_id": pair.base.label.adjudication_id,
            "intervened_gold": intervened_label,
            "base_prediction": base["predicted_class"],
            "intervened_prediction": intervened["predicted_class"],
            "base_abstained": base["decision_status"] == "abstained",
            "intervened_abstained": intervened["decision_status"] == "abstained",
            "base_correct": base["predicted_class"] == base_label,
            "intervened_correct": intervened["predicted_class"] == intervened_label,
            "prediction_changed": base["predicted_class"] != intervened["predicted_class"],
            "probability_l1_delta": l1,
        })

    count = len(rows)
    unchanged_gold_rows = [row for row in rows if not row["gold_label_changed"]]
    prediction_transition_counts = {
        f"{left}->{right}": sum(
            row["base_prediction"] == left and row["intervened_prediction"] == right
            for row in rows
        )
        for left in (0, 1, 2) for right in (0, 1, 2)
    }
    return {
        "schema_version": 1,
        "evaluation": "held_out_context_intervention_sensitivity",
        "pair_count": count,
        "base_top1_accuracy": sum(row["base_correct"] for row in rows) / count,
        "intervened_top1_accuracy": sum(row["intervened_correct"] for row in rows) / count,
        "prediction_change_rate": sum(row["prediction_changed"] for row in rows) / count,
        "gold_label_change_rate": sum(row["gold_label_changed"] for row in rows) / count,
        "unchanged_gold_pair_count": len(unchanged_gold_rows),
        "prediction_change_rate_when_gold_unchanged": (
            sum(row["prediction_changed"] for row in unchanged_gold_rows)
            / len(unchanged_gold_rows) if unchanged_gold_rows else None
        ),
        "prediction_transition_counts": prediction_transition_counts,
        "base_abstention_rate": sum(row["base_abstained"] for row in rows) / count,
        "intervened_abstention_rate": sum(row["intervened_abstained"] for row in rows) / count,
        "mean_probability_l1_delta": sum(row["probability_l1_delta"] for row in rows) / count,
        "causal_identification_claim": False,
        "gold_generation": False,
        "results": rows,
    }
